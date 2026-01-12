# ds1d_unisolver_v1.py
# v1：Diffusion-Sorption 1D 数据加载器（统一 cond schema），输出 (x, y, cond)。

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
class DSCondSpec:
    eq_id: int
    bc_type: int
    domain: Sequence[float]
    point_source: str
    point_dim: int


class DS1DUnisolver(Dataset):
    def __init__(
        self,
        h5_path: str,
        split: str = "train",
        seed: int = 0,
        n_res: int = 128,
        timesteps: int = 21,
        n_train_traj: int = 4500,
        n_test_traj: int = 1000,
        include_grid: bool = True,
        normalize: bool = True,
        stats: Optional[Dict[str, float]] = None,
        cond_spec: Optional[DSCondSpec] = None,
        dataset_name: Optional[str] = None,
        cond_registry_path: Optional[str] = None,
        # overrides
        eq_id: Optional[int] = None,
        bc_type: Optional[int] = None,
        domain: Optional[float] = None,
        point_source: Optional[str] = None,
        point_dim: Optional[int] = None,
    ):
        super().__init__()
        assert split in ("train", "test")

        self.h5_path = h5_path
        self.include_grid = include_grid

        with h5py.File(h5_path, "r") as f:
            all_groups = sorted(list(f.keys()))
            if len(all_groups) == 0:
                raise ValueError(f"No groups found in {h5_path}")

            g0 = f[all_groups[0]]
            if "grid" not in g0 or "x" not in g0["grid"]:
                raise KeyError("Expected group['grid']['x'] in DS .h5 file")
            xcoord_full = np.asarray(g0["grid"]["x"], dtype=np.float32)

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(all_groups))
        train_ids = perm[:n_train_traj]
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]
        chosen = train_ids if split == "train" else test_ids

        self.group_names = [all_groups[i] for i in chosen]
        self.N = len(self.group_names)

        idx = np.linspace(0, len(xcoord_full) - 1, n_res, dtype=np.int64)
        self.xcoord = xcoord_full[idx]

        self.reduced_resolution_t = 5
        self.timesteps = timesteps

        if normalize:
            if stats is None:
                mean, std = self._compute_train_stats(
                    h5_path=h5_path,
                    group_names=[all_groups[i] for i in train_ids],
                    x_idx=idx,
                    reduced_resolution_t=self.reduced_resolution_t,
                    timesteps=self.timesteps,
                )
                self.stats = {"mean": float(mean), "std": float(std)}
            else:
                self.stats = stats
        else:
            self.stats = {"mean": 0.0, "std": 1.0}

        self.T = timesteps
        self.X = n_res
        self.pairs_per_traj = self.T - 1
        self.length = self.N * self.pairs_per_traj
        self._x_idx = idx

        if cond_spec is None:
            name = dataset_name or "ds1d"
            rule = get_rule_for_dataset(
                dataset_name=name,
                path=h5_path,
                loader="data.ds1d_unisolver_v1.load_DS1D_Unisolver",
                registry_path=cond_registry_path or "configs/pde_conditions.yaml",
                eq_id_enum=EqID,
                bc_enum=BCType,
            )
            domain_val = [float(domain)] if domain is not None else list(infer_domain_value(rule, path=h5_path))
            cond_spec = DSCondSpec(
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

    @staticmethod
    def _compute_train_stats(h5_path, group_names, x_idx, reduced_resolution_t, timesteps):
        count = 0
        sum_ = 0.0
        sumsq = 0.0

        with h5py.File(h5_path, "r") as f:
            for gname in group_names:
                dset = f[gname]["data"]
                u = np.asarray(dset[:, x_idx, :], dtype=np.float32)
                u = u[::reduced_resolution_t, :, :]
                u = u[:timesteps, :, :]
                arr = u.reshape(-1)
                count += arr.size
                sum_ += float(arr.sum())
                sumsq += float((arr * arr).sum())

        mean = sum_ / max(count, 1)
        var = sumsq / max(count, 1) - mean * mean
        std = float(np.sqrt(max(var, 0.0)) + 1e-8)
        return mean, std

    def __len__(self):
        return self.length

    def _build_cond(self) -> Dict[str, torch.Tensor]:
        eq_id = torch.tensor(self.cond_spec.eq_id, dtype=torch.long)
        bc_type = torch.tensor(self.cond_spec.bc_type, dtype=torch.long)
        domain = torch.tensor(self.cond_spec.domain, dtype=torch.float32).view(-1)
        return {
            "eq_id": eq_id,
            "bc_type": bc_type,
            "domain": domain,
            "point": self.point.clone() if self.point is not None else None,
            "point_mask": self.point_mask.clone() if self.point_mask is not None else None,
            "eq_embed": None,
        }

    def __getitem__(self, idx):
        traj_id = idx // self.pairs_per_traj
        t = idx % self.pairs_per_traj
        gname = self.group_names[traj_id]

        with h5py.File(self.h5_path, "r") as f:
            dset = f[gname]["data"]
            u = np.asarray(dset[:, self._x_idx, :], dtype=np.float32)
            u = u[::self.reduced_resolution_t, :, :]
            u = u[: self.timesteps, :, :]

        u_t = u[t]
        u_tp1 = u[t + 1]

        m, s = self.stats["mean"], self.stats["std"]
        u_t = (u_t - m) / s
        u_tp1 = (u_tp1 - m) / s

        x = torch.from_numpy(u_t).float()
        y = torch.from_numpy(u_tp1).float()

        if self.include_grid:
            g = torch.from_numpy(self.xcoord).float().unsqueeze(-1)
            x = torch.cat([x, g], dim=-1)

        cond = self._build_cond()
        return x, y, cond


def load_DS1D_Unisolver(
    h5_path: str,
    batch_size: int = 32,
    seed: int = 0,
    n_res: int = 128,
    timesteps: int = 21,
    n_train_traj: int = 4500,
    n_test_traj: int = 1000,
    include_grid: bool = True,
    normalize: bool = True,
    num_workers: int = 0,
    dataset_name: Optional[str] = None,
    cond_registry_path: Optional[str] = None,
    # overrides
    eq_id: Optional[int] = None,
    bc_type: Optional[int] = None,
    domain: Optional[float] = None,
    point_source: Optional[str] = None,
    point_dim: Optional[int] = None,
):
    train_ds = DS1DUnisolver(
        h5_path=h5_path,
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
    test_ds = DS1DUnisolver(
        h5_path=h5_path,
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
