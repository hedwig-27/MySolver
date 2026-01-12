# burgers1d_unisolver.py
#
# Burgers 1D dataset loader (Unisolver-ready) using unified conditioning schema from cond.py.
#
# Output per sample:
#   x:   (X, Cin)  where Cin = 1 (+1 if include_grid)
#   y:   (X, 1)
#   cond (dict):
#     - eq_id:   LongTensor ()
#     - bc_type: LongTensor ()
#     - domain:  FloatTensor (Dd,)  (here Dd=1 -> [nu])
#
# Collated by DataLoader into:
#   - eq_id:   (B,)
#   - bc_type: (B,)
#   - domain:  (B, 1)
#
# Notes:
#   - We do NOT add point-wise components because this dataset doesn't provide forcing/geometry/bc-value fields.
#   - We do NOT use LLM embedding; later you can simulate it inside the model from (eq_id, domain).

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from utils.cond import EqID, BCType


def _infer_nu_from_path(hdf5_path: str) -> Optional[float]:
    """
    Try to infer viscosity nu from filename patterns, e.g.:
      1D_Burgers_Sols_Nu0.001.hdf5
      ..._nu0.01...
    Returns None if not found.
    """
    name = hdf5_path.replace("\\", "/").split("/")[-1]
    m = re.search(r"(?:Nu|nu)([0-9]*\.?[0-9]+(?:e-?\d+)?)", name)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


@dataclass(frozen=True)
class BurgersCondSpec:
    eq_id: int = int(EqID.BURGERS_1D)
    bc_type: int = int(BCType.PERIODIC)
    nu: float = 0.001


class Burgers1DUnisolver(Dataset):
    """
    UPS-aligned 1D Burgers one-step dataset.

    - Reads HDF5 with keys: 'tensor' and 'x-coordinate'
    - Spatial downsample to n_res
    - Time downsample by reduced_resolution_t=5 (to match typical UPS scripts)
    - Builds one-step pairs: (u_t -> u_{t+1})
    - Normalizes using train split stats if normalize=True
    - Returns (x, y, cond) where cond follows cond.py schema
    """

    def __init__(
        self,
        hdf5_path: str,
        split: str = "train",
        seed: int = 0,
        n_res: int = 128,
        timesteps: int = 41,          # after time downsample and truncation
        n_train_traj: int = 4500,
        n_test_traj: int = 1000,
        include_grid: bool = True,
        normalize: bool = True,
        stats: Optional[Dict[str, float]] = None,
        cond_spec: Optional[BurgersCondSpec] = None,
    ):
        super().__init__()
        assert split in ("train", "test")

        with h5py.File(hdf5_path, "r") as f:
            u = np.asarray(f["tensor"], dtype=np.float32)          # (N, T, X)
            xcoord = np.asarray(f["x-coordinate"], dtype=np.float32)

        # spatial resample to n_res
        idx = np.linspace(0, u.shape[-1] - 1, n_res, dtype=np.int64)
        u = u[:, :, idx]
        xcoord = xcoord[idx]

        # time downsample
        reduced_resolution_t = 5
        u = u[:, ::reduced_resolution_t, :]

        # truncate timesteps
        u = u[:, :timesteps, :]

        # split trajectories (permute by seed)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(u))
        train_ids = perm[:n_train_traj]
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]
        ids = train_ids if split == "train" else test_ids

        self.u = u[ids]  # (Nsplit, T, X)
        self.xcoord = xcoord
        self.include_grid = include_grid

        # normalization stats
        if normalize:
            if stats is None:
                mean = float(u[train_ids].mean())
                std = float(u[train_ids].std() + 1e-8)
                self.stats = {"mean": mean, "std": std}
            else:
                self.stats = stats
        else:
            self.stats = {"mean": 0.0, "std": 1.0}

        self.N, self.T, self.X = self.u.shape
        self.pairs_per_traj = self.T - 1
        self.length = self.N * self.pairs_per_traj

        # conditioning spec
        if cond_spec is None:
            nu_guess = _infer_nu_from_path(hdf5_path)
            nu_val = float(nu_guess) if nu_guess is not None else 0.001
            cond_spec = BurgersCondSpec(nu=nu_val)
        self.cond_spec = cond_spec

    def __len__(self):
        return self.length

    def _build_cond(self) -> Dict[str, torch.Tensor]:
        """
        Returns per-sample cond dict following required schema keys:
          - eq_id:   LongTensor ()
          - bc_type: LongTensor ()
          - domain:  FloatTensor (Dd,)  (here Dd=1 -> [nu])
        """
        eq_id = torch.tensor(self.cond_spec.eq_id, dtype=torch.long)
        bc_type = torch.tensor(self.cond_spec.bc_type, dtype=torch.long)
        nu = torch.tensor(self.cond_spec.nu, dtype=torch.float32)

        # domain-wise continuous parameters (Dd=1)
        domain = nu.view(1)  # (1,)

        return {"eq_id": eq_id, "bc_type": bc_type, "domain": domain}

    def __getitem__(self, idx: int):
        traj_id = idx // self.pairs_per_traj
        t = idx % self.pairs_per_traj

        u_t = self.u[traj_id, t]
        u_tp1 = self.u[traj_id, t + 1]

        m, s = self.stats["mean"], self.stats["std"]
        u_t = (u_t - m) / s
        u_tp1 = (u_tp1 - m) / s

        x = torch.from_numpy(u_t).float().unsqueeze(-1)      # (X, 1)
        y = torch.from_numpy(u_tp1).float().unsqueeze(-1)    # (X, 1)

        if self.include_grid:
            g = torch.from_numpy(self.xcoord).float().unsqueeze(-1)  # (X, 1)
            x = torch.cat([x, g], dim=-1)  # (X, 2)

        cond = self._build_cond()
        return x, y, cond


def load_Burgers1D_Unisolver(
    hdf5_path: str,
    batch_size: int = 32,
    seed: int = 0,
    n_res: int = 128,
    timesteps: int = 41,
    n_train_traj: int = 4500,
    n_test_traj: int = 1000,
    include_grid: bool = True,
    normalize: bool = True,
    num_workers: int = 0,
    # conditioning overrides
    eq_id: int = int(EqID.BURGERS_1D),
    bc_type: int = int(BCType.PERIODIC),
    nu: Optional[float] = None,
):
    """
    Returns:
      train_loader, test_loader, stats

    The returned loaders yield (x, y, cond), with cond keys required by cond.py schema.
    """
    if nu is None:
        nu_guess = _infer_nu_from_path(hdf5_path)
        nu_val = float(nu_guess) if nu_guess is not None else 0.001
    else:
        nu_val = float(nu)

    cond_spec = BurgersCondSpec(eq_id=int(eq_id), bc_type=int(bc_type), nu=float(nu_val))

    train_ds = Burgers1DUnisolver(
        hdf5_path=hdf5_path,
        split="train",
        seed=seed,
        n_res=n_res,
        timesteps=timesteps,
        n_train_traj=n_train_traj,
        n_test_traj=n_test_traj,
        include_grid=include_grid,
        normalize=normalize,
        stats=None,
        cond_spec=cond_spec,
    )
    test_ds = Burgers1DUnisolver(
        hdf5_path=hdf5_path,
        split="test",
        seed=seed,
        n_res=n_res,
        timesteps=timesteps,
        n_train_traj=n_train_traj,
        n_test_traj=n_test_traj,
        include_grid=include_grid,
        normalize=normalize,
        stats=train_ds.stats,
        cond_spec=cond_spec,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, test_loader, train_ds.stats
