# burgers1d_unisolver_v1.py
# v1：Burgers1D 数据加载器（统一 cond schema），输出 (x, y, cond)。

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from utils.cond import EqID, BCType
from utils.cond_registry import build_point_field, get_rule_for_dataset, infer_domain_value


@dataclass(frozen=True)
class BurgersCondSpec:
    eq_id: int
    bc_type: int
    domain: Sequence[float]
    point_source: str
    point_dim: int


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
        dataset_name: Optional[str] = None,
        cond_registry_path: Optional[str] = None,
        cond_spec: Optional[BurgersCondSpec] = None,
        # overrides
        eq_id: Optional[int] = None,
        bc_type: Optional[int] = None,
        domain: Optional[float] = None,
        point_source: Optional[str] = None,
        point_dim: Optional[int] = None,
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
            name = dataset_name or "burgers"
            rule = get_rule_for_dataset(
                dataset_name=name,
                path=hdf5_path,
                loader="data.burgers1d_unisolver_v1.load_Burgers1D_Unisolver",
                registry_path=cond_registry_path or "configs/pde_conditions.yaml",
                eq_id_enum=EqID,
                bc_enum=BCType,
            )
            domain_val = [float(domain)] if domain is not None else list(infer_domain_value(rule, path=hdf5_path))
            cond_spec = BurgersCondSpec(
                eq_id=int(eq_id) if eq_id is not None else int(rule.eq_id),
                bc_type=int(bc_type) if bc_type is not None else int(rule.bc_type),
                domain=domain_val,
                point_source=point_source or rule.point_source,
                point_dim=int(point_dim) if point_dim is not None else int(rule.point_dim),
            )
        self.cond_spec = cond_spec

        point, point_mask = build_point_field(
            source=self.cond_spec.point_source,
            xcoord=self.xcoord,
            domain=self.cond_spec.domain,
            point_dim=self.cond_spec.point_dim,
        )
        self.point = point
        self.point_mask = point_mask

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
        domain = torch.tensor(self.cond_spec.domain, dtype=torch.float32).view(-1)

        cond = {
            "eq_id": eq_id,
            "bc_type": bc_type,
            "domain": domain,
            "point": self.point.clone() if self.point is not None else None,
            "point_mask": self.point_mask.clone() if self.point_mask is not None else None,
            "eq_embed": None,
        }
        return cond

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
    dataset_name: Optional[str] = None,
    cond_registry_path: Optional[str] = None,
    # conditioning overrides
    eq_id: Optional[int] = None,
    bc_type: Optional[int] = None,
    nu: Optional[float] = None,
    domain: Optional[float] = None,
    point_source: Optional[str] = None,
    point_dim: Optional[int] = None,
):
    if domain is None and nu is not None:
        domain = float(nu)
    """
    Returns:
      train_loader, test_loader, stats

    The returned loaders yield (x, y, cond), with cond keys required by cond.py schema.
    """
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
        dataset_name=dataset_name,
        cond_registry_path=cond_registry_path,
        cond_spec=None,
        eq_id=eq_id,
        bc_type=bc_type,
        domain=domain,
        point_source=point_source,
        point_dim=point_dim,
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
        dataset_name=dataset_name,
        cond_registry_path=cond_registry_path,
        cond_spec=None,
        eq_id=eq_id,
        bc_type=bc_type,
        domain=domain,
        point_source=point_source,
        point_dim=point_dim,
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
