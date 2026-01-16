# burgers1d_unisolver_v1.py
# v1：Burgers1D 数据加载器（统一 cond schema），输出 (x, y, cond)。

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, List

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from cond import EqID, BCType
from cond.registry import (
    build_point_field,
    get_eq_embed_for_rule,
    get_rule_for_dataset,
    infer_domain_vector,
)


@dataclass(frozen=True)
class BurgersCondSpec:
    eq_id: int
    bc_type: int
    domain: Sequence[float]
    domain_mask: Sequence[float]
    point_sources: Sequence[str]
    point_source_dims: Sequence[int]
    point_include_comp_mask: bool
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
        task: str = "one_step",
        num_query: int = 8192,
        coord_norm: bool = True,
        coord_order: str = "xt",
        dataset_name: Optional[str] = None,
        cond_registry_path: Optional[str] = None,
        eq_embed_path: Optional[str] = None,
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
            tcoord = np.asarray(f.get("t-coordinate", np.arange(u.shape[1])), dtype=np.float32)

        # spatial resample to n_res
        idx = np.linspace(0, u.shape[-1] - 1, n_res, dtype=np.int64)
        u = u[:, :, idx]
        xcoord = xcoord[idx]

        # time downsample
        reduced_resolution_t = 5
        u = u[:, ::reduced_resolution_t, :]
        tcoord = tcoord[::reduced_resolution_t]

        # truncate timesteps
        u = u[:, :timesteps, :]
        tcoord = tcoord[:timesteps]

        # split trajectories (permute by seed)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(u))
        train_ids = perm[:n_train_traj]
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]
        ids = train_ids if split == "train" else test_ids

        self.u = u[ids]  # (Nsplit, T, X)
        self.xcoord = xcoord
        self.tcoord = tcoord
        self.include_grid = include_grid
        self.task = task
        self.num_query = int(num_query)
        self.coord_norm = bool(coord_norm)
        self.coord_order = str(coord_order).lower()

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
        self.length = self.N if self.task == "inr" else self.N * self.pairs_per_traj

        # conditioning spec
        name = dataset_name or "burgers"
        rule = get_rule_for_dataset(
            dataset_name=name,
            path=hdf5_path,
            loader="dataloader.unisolver.load_Burgers1D_Unisolver",
            registry_path=cond_registry_path or "cond/pde_conditions.yaml",
            eq_id_enum=EqID,
            bc_enum=BCType,
        )

        if cond_spec is None:
            domain_val, domain_mask = infer_domain_vector(rule, path=hdf5_path)
            if domain is not None:
                domain_val = [float(domain)] + list(domain_val[1:])
            cond_spec = BurgersCondSpec(
                eq_id=int(eq_id) if eq_id is not None else int(rule.eq_id),
                bc_type=int(bc_type) if bc_type is not None else int(rule.bc_type),
                domain=domain_val,
                domain_mask=domain_mask,
                point_sources=rule.point_sources,
                point_source_dims=rule.point_source_dims,
                point_include_comp_mask=rule.point_include_comp_mask,
                point_dim=int(point_dim) if point_dim is not None else int(rule.point_dim),
            )
        self.cond_spec = cond_spec
        if rule.eq_embed_dim > 0 and rule.eq_embed_source != "none":
            self.eq_embed = get_eq_embed_for_rule(rule, eq_embed_path)
        else:
            self.eq_embed = torch.empty((0,), dtype=torch.float32)

        point, point_mask = build_point_field(
            sources=self.cond_spec.point_sources,
            source_dims=self.cond_spec.point_source_dims,
            include_comp_mask=self.cond_spec.point_include_comp_mask,
            xcoord=self.xcoord,
            domain=self.cond_spec.domain,
            point_dim=self.cond_spec.point_dim,
        )
        self.point = point
        self.point_mask = point_mask
        self.domain_mask = torch.tensor(self.cond_spec.domain_mask, dtype=torch.float32).view(-1)

        # INR coordinate cache
        if self.task == "inr":
            xq = self.xcoord
            tq = self.tcoord[1:]
            if self.coord_norm:
                if xq.max() > xq.min():
                    xq = (xq - xq.min()) / (xq.max() - xq.min())
                if tq.max() > tq.min():
                    tq = (tq - tq.min()) / (tq.max() - tq.min())
            if self.coord_order == "xt":
                Xq, Tq = np.meshgrid(xq, tq)
                coords = np.stack([Xq, Tq], axis=-1).reshape(-1, 2).astype(np.float32)
            elif self.coord_order == "tx":
                Tq, Xq = np.meshgrid(tq, xq, indexing="ij")
                coords = np.stack([Tq, Xq], axis=-1).reshape(-1, 2).astype(np.float32)
            else:
                raise ValueError(f"coord_order must be 'xt' or 'tx', got {self.coord_order}")
            t_idx, x_idx = np.meshgrid(np.arange(1, self.T), np.arange(self.X), indexing="ij")
            tx_idx = np.stack([t_idx.reshape(-1), x_idx.reshape(-1)], axis=-1).astype(np.int64)
            self.tx_coords = coords
            self.tx_indices = tx_idx

    def __len__(self):
        return self.length

    def get_trajectory(self, traj_id: int) -> np.ndarray:
        u = self.u[traj_id]
        m, s = self.stats["mean"], self.stats["std"]
        return (u - m) / s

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
            "domain_mask": self.domain_mask.clone(),
            "point": self.point.clone() if self.point is not None else None,
            "point_mask": self.point_mask.clone() if self.point_mask is not None else None,
            "eq_embed": self.eq_embed.clone() if self.eq_embed.numel() > 0 else torch.empty((0,), dtype=torch.float32),
        }
        return cond

    def __getitem__(self, idx: int):
        if self.task == "inr":
            traj_id = idx
            t = 0
        else:
            traj_id = idx // self.pairs_per_traj
            t = idx % self.pairs_per_traj

        if self.task == "inr":
            u_t = self.u[traj_id, 0]
            if self.num_query <= 0:
                raise ValueError("num_query must be > 0 for INR task")
            sel = np.random.randint(0, self.tx_coords.shape[0], size=self.num_query)
            t_idx = self.tx_indices[sel, 0]
            x_idx = self.tx_indices[sel, 1]
            u_tp1 = self.u[traj_id, t_idx, x_idx]
        else:
            u_t = self.u[traj_id, t]
            u_tp1 = self.u[traj_id, t + 1]

        m, s = self.stats["mean"], self.stats["std"]
        u_t = (u_t - m) / s
        u_tp1 = (u_tp1 - m) / s

        x = torch.from_numpy(u_t).float().unsqueeze(-1)      # (X, 1)
        if self.task == "inr":
            y = torch.from_numpy(u_tp1).float().unsqueeze(-1)  # (Nq, 1)
        else:
            y = torch.from_numpy(u_tp1).float().unsqueeze(-1)  # (X, 1)

        if self.include_grid:
            g = torch.from_numpy(self.xcoord).float().unsqueeze(-1)  # (X, 1)
            x = torch.cat([x, g], dim=-1)  # (X, 2)

        cond = self._build_cond()
        if self.task == "inr":
            cond["query_coords"] = torch.from_numpy(self.tx_coords[sel]).float()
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
    task: str = "one_step",
    num_query: int = 8192,
    coord_norm: bool = True,
    coord_order: str = "xt",
    num_workers: int = 0,
    dataset_name: Optional[str] = None,
    cond_registry_path: Optional[str] = None,
    eq_embed_path: Optional[str] = None,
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
        task=task,
        num_query=num_query,
        coord_norm=coord_norm,
        coord_order=coord_order,
        stats=None,
        dataset_name=dataset_name,
        cond_registry_path=cond_registry_path,
        eq_embed_path=eq_embed_path,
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
        task=task,
        num_query=num_query,
        coord_norm=coord_norm,
        coord_order=coord_order,
        stats=train_ds.stats,
        dataset_name=dataset_name,
        cond_registry_path=cond_registry_path,
        eq_embed_path=eq_embed_path,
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
