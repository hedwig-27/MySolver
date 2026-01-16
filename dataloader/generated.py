"""Generated dataset loaders for FNO/Unisolver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from cond import EqID, BCType
from cond.registry import get_eq_embed_for_rule, get_rule_for_dataset


class GeneratedAdvection1D(Dataset):
    """Generated 1D advection dataset (tensor + velocity field)."""

    def __init__(
        self,
        hdf5_path: str,
        split: str = "train",
        seed: int = 0,
        n_res: int = 128,
        timesteps: int = 41,
        n_train_traj: int = 200,
        n_test_traj: int = 50,
        include_grid: bool = True,
        normalize: bool = True,
        stats: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        assert split in ("train", "test")

        with h5py.File(hdf5_path, "r") as f:
            u = np.asarray(f["tensor"], dtype=np.float32)
            xcoord = np.asarray(f["x-coordinate"], dtype=np.float32)

        # optional spatial sampling
        idx = np.linspace(0, u.shape[-1] - 1, n_res, dtype=np.int64)
        u = u[:, :, idx]
        xcoord = xcoord[idx]

        u = u[:, :timesteps, :]

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(u))
        train_ids = perm[:n_train_traj]
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]
        ids = train_ids if split == "train" else test_ids

        self.u = u[ids]
        self.include_grid = include_grid
        self.xcoord = xcoord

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

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        traj_id = idx // self.pairs_per_traj
        t = idx % self.pairs_per_traj
        u_t = self.u[traj_id, t]
        u_tp1 = self.u[traj_id, t + 1]

        m, s = self.stats["mean"], self.stats["std"]
        u_t = (u_t - m) / s
        u_tp1 = (u_tp1 - m) / s

        x = torch.from_numpy(u_t).float().unsqueeze(-1)
        y = torch.from_numpy(u_tp1).float().unsqueeze(-1)

        if self.include_grid:
            g = torch.from_numpy(self.xcoord).float().unsqueeze(-1)
            x = torch.cat([x, g], dim=-1)

        return x, y


@dataclass(frozen=True)
class GenAdvectionCondSpec:
    eq_id: int
    bc_type: int
    domain_schema: Sequence[str]
    eq_embed: torch.Tensor


class GeneratedAdvection1DUnisolver(Dataset):
    """Generated 1D advection dataset for Unisolver with point-wise velocity field."""

    def __init__(
        self,
        hdf5_path: str,
        split: str = "train",
        seed: int = 0,
        n_res: int = 128,
        timesteps: int = 41,
        n_train_traj: int = 200,
        n_test_traj: int = 50,
        include_grid: bool = False,
        normalize: bool = True,
        stats: Optional[Dict[str, float]] = None,
        task: str = "one_step",
        dataset_name: Optional[str] = None,
        cond_registry_path: Optional[str] = None,
        eq_embed_path: Optional[str] = None,
    ):
        super().__init__()
        assert split in ("train", "test")
        if task != "one_step":
            raise ValueError("GeneratedAdvection1DUnisolver only supports one_step task")

        with h5py.File(hdf5_path, "r") as f:
            u = np.asarray(f["tensor"], dtype=np.float32)
            xcoord = np.asarray(f["x-coordinate"], dtype=np.float32)
            velocity_full = np.asarray(f["velocity"], dtype=np.float32)
            beta_vals = np.asarray(f.get("beta", np.zeros((u.shape[0],), dtype=np.float32)), dtype=np.float32)
            if "velocity_tilde" in f:
                velocity = np.asarray(f["velocity_tilde"], dtype=np.float32)
            else:
                velocity = velocity_full - beta_vals.reshape(-1, 1)

        idx = np.linspace(0, u.shape[-1] - 1, n_res, dtype=np.int64)
        u = u[:, :, idx]
        xcoord = xcoord[idx]
        velocity = velocity[:, idx]

        u = u[:, :timesteps, :]

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(u))
        train_ids = perm[:n_train_traj]
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]
        ids = train_ids if split == "train" else test_ids

        self.u = u[ids]
        self.velocity = velocity[ids]
        self.beta_vals = beta_vals[ids]
        self.include_grid = include_grid
        self.xcoord = xcoord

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

        name = dataset_name or "gen_advection"
        rule = get_rule_for_dataset(
            dataset_name=name,
            path=hdf5_path,
            loader="dataloader.unisolver.load_GeneratedAdvection1D_Unisolver",
            registry_path=cond_registry_path or "cond/pde_conditions.yaml",
            eq_id_enum=EqID,
            bc_enum=BCType,
        )
        eq_embed = get_eq_embed_for_rule(rule, eq_embed_path)
        self.cond_spec = GenAdvectionCondSpec(
            eq_id=int(rule.eq_id),
            bc_type=int(rule.bc_type),
            domain_schema=rule.domain_schema,
            eq_embed=eq_embed,
        )

    def __len__(self):
        return self.length

    def _build_cond(self, beta: float, velocity: np.ndarray) -> Dict[str, torch.Tensor]:
        eq_id = torch.tensor(self.cond_spec.eq_id, dtype=torch.long)
        bc_type = torch.tensor(self.cond_spec.bc_type, dtype=torch.long)

        # domain schema is [nu, beta, D]
        domain = torch.tensor([0.0, float(beta), 0.0], dtype=torch.float32)
        domain_mask = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)

        point = torch.from_numpy(velocity).float().unsqueeze(-1)
        point_mask = torch.ones((point.shape[0],), dtype=torch.bool)

        cond = {
            "eq_id": eq_id,
            "bc_type": bc_type,
            "domain": domain,
            "domain_mask": domain_mask,
            "point": point,
            "point_mask": point_mask,
            "eq_embed": self.cond_spec.eq_embed.clone() if self.cond_spec.eq_embed.numel() > 0 else torch.empty((0,), dtype=torch.float32),
        }
        return cond

    def __getitem__(self, idx):
        traj_id = idx // self.pairs_per_traj
        t = idx % self.pairs_per_traj

        u_t = self.u[traj_id, t]
        u_tp1 = self.u[traj_id, t + 1]
        beta = float(self.beta_vals[traj_id])
        velocity = self.velocity[traj_id]

        m, s = self.stats["mean"], self.stats["std"]
        u_t = (u_t - m) / s
        u_tp1 = (u_tp1 - m) / s

        x = torch.from_numpy(u_t).float().unsqueeze(-1)
        y = torch.from_numpy(u_tp1).float().unsqueeze(-1)

        if self.include_grid:
            g = torch.from_numpy(self.xcoord).float().unsqueeze(-1)
            x = torch.cat([x, g], dim=-1)

        cond = self._build_cond(beta, velocity)
        return x, y, cond


def load_GeneratedAdvection1D(
    hdf5_path: str,
    batch_size: int = 32,
    seed: int = 0,
    n_res: int = 128,
    timesteps: int = 41,
    n_train_traj: int = 200,
    n_test_traj: int = 50,
    include_grid: bool = True,
    normalize: bool = True,
    num_workers: int = 0,
):
    train_ds = GeneratedAdvection1D(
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
    )
    test_ds = GeneratedAdvection1D(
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
    )

    return (
        DataLoader(train_ds, batch_size, shuffle=True, drop_last=True, num_workers=num_workers),
        DataLoader(test_ds, batch_size, shuffle=False, num_workers=num_workers),
        train_ds.stats,
    )


def load_GeneratedAdvection1D_Unisolver(
    hdf5_path: str,
    batch_size: int = 32,
    seed: int = 0,
    n_res: int = 128,
    timesteps: int = 41,
    n_train_traj: int = 200,
    n_test_traj: int = 50,
    include_grid: bool = False,
    normalize: bool = True,
    num_workers: int = 0,
    dataset_name: Optional[str] = None,
    cond_registry_path: Optional[str] = None,
    eq_embed_path: Optional[str] = None,
    task: str = "one_step",
    num_query: int = 0,
    coord_norm: bool = False,
):
    train_ds = GeneratedAdvection1DUnisolver(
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
        task=task,
        dataset_name=dataset_name,
        cond_registry_path=cond_registry_path,
        eq_embed_path=eq_embed_path,
    )
    test_ds = GeneratedAdvection1DUnisolver(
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
        task=task,
        dataset_name=dataset_name,
        cond_registry_path=cond_registry_path,
        eq_embed_path=eq_embed_path,
    )

    return (
        DataLoader(train_ds, batch_size, shuffle=True, drop_last=True, num_workers=num_workers),
        DataLoader(test_ds, batch_size, shuffle=False, num_workers=num_workers),
        train_ds.stats,
    )


class GeneratedBurgers1D(Dataset):
    """Generated 1D Burgers dataset (tensor + forcing)."""

    def __init__(
        self,
        hdf5_path: str,
        split: str = "train",
        seed: int = 0,
        n_res: int = 128,
        timesteps: int = 41,
        n_train_traj: int = 200,
        n_test_traj: int = 50,
        include_grid: bool = True,
        normalize: bool = True,
        stats: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        assert split in ("train", "test")

        with h5py.File(hdf5_path, "r") as f:
            u = np.asarray(f["tensor"], dtype=np.float32)
            xcoord = np.asarray(f["x-coordinate"], dtype=np.float32)

        idx = np.linspace(0, u.shape[-1] - 1, n_res, dtype=np.int64)
        u = u[:, :, idx]
        xcoord = xcoord[idx]
        u = u[:, :timesteps, :]

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(u))
        train_ids = perm[:n_train_traj]
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]
        ids = train_ids if split == "train" else test_ids

        self.u = u[ids]
        self.include_grid = include_grid
        self.xcoord = xcoord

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

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        traj_id = idx // self.pairs_per_traj
        t = idx % self.pairs_per_traj
        u_t = self.u[traj_id, t]
        u_tp1 = self.u[traj_id, t + 1]

        m, s = self.stats["mean"], self.stats["std"]
        u_t = (u_t - m) / s
        u_tp1 = (u_tp1 - m) / s

        x = torch.from_numpy(u_t).float().unsqueeze(-1)
        y = torch.from_numpy(u_tp1).float().unsqueeze(-1)

        if self.include_grid:
            g = torch.from_numpy(self.xcoord).float().unsqueeze(-1)
            x = torch.cat([x, g], dim=-1)

        return x, y


@dataclass(frozen=True)
class GenBurgersCondSpec:
    eq_id: int
    bc_type: int
    eq_embed: torch.Tensor


class GeneratedBurgers1DUnisolver(Dataset):
    """Generated 1D Burgers dataset for Unisolver with forcing field."""

    def __init__(
        self,
        hdf5_path: str,
        split: str = "train",
        seed: int = 0,
        n_res: int = 128,
        timesteps: int = 41,
        n_train_traj: int = 200,
        n_test_traj: int = 50,
        include_grid: bool = False,
        normalize: bool = True,
        stats: Optional[Dict[str, float]] = None,
        task: str = "one_step",
        dataset_name: Optional[str] = None,
        cond_registry_path: Optional[str] = None,
        eq_embed_path: Optional[str] = None,
    ):
        super().__init__()
        assert split in ("train", "test")
        if task != "one_step":
            raise ValueError("GeneratedBurgers1DUnisolver only supports one_step task")

        with h5py.File(hdf5_path, "r") as f:
            u = np.asarray(f["tensor"], dtype=np.float32)
            xcoord = np.asarray(f["x-coordinate"], dtype=np.float32)
            forcing = np.asarray(f["forcing"], dtype=np.float32)
            nu_vals = np.asarray(f.get("nu", np.zeros((u.shape[0],), dtype=np.float32)), dtype=np.float32)

        idx = np.linspace(0, u.shape[-1] - 1, n_res, dtype=np.int64)
        u = u[:, :, idx]
        xcoord = xcoord[idx]
        forcing = forcing[:, idx]
        u = u[:, :timesteps, :]

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(u))
        train_ids = perm[:n_train_traj]
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]
        ids = train_ids if split == "train" else test_ids

        self.u = u[ids]
        self.forcing = forcing[ids]
        self.nu_vals = nu_vals[ids]
        self.include_grid = include_grid
        self.xcoord = xcoord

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

        name = dataset_name or "gen_burgers"
        rule = get_rule_for_dataset(
            dataset_name=name,
            path=hdf5_path,
            loader="dataloader.unisolver.load_GeneratedBurgers1D_Unisolver",
            registry_path=cond_registry_path or "cond/pde_conditions.yaml",
            eq_id_enum=EqID,
            bc_enum=BCType,
        )
        eq_embed = get_eq_embed_for_rule(rule, eq_embed_path)
        self.cond_spec = GenBurgersCondSpec(
            eq_id=int(rule.eq_id),
            bc_type=int(rule.bc_type),
            eq_embed=eq_embed,
        )

    def __len__(self):
        return self.length

    def _build_cond(self, nu: float, forcing: np.ndarray) -> Dict[str, torch.Tensor]:
        eq_id = torch.tensor(self.cond_spec.eq_id, dtype=torch.long)
        bc_type = torch.tensor(self.cond_spec.bc_type, dtype=torch.long)
        domain = torch.tensor([float(nu), 0.0, 0.0], dtype=torch.float32)
        domain_mask = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)

        point = torch.from_numpy(forcing).float().unsqueeze(-1)
        point_mask = torch.ones((point.shape[0],), dtype=torch.bool)

        cond = {
            "eq_id": eq_id,
            "bc_type": bc_type,
            "domain": domain,
            "domain_mask": domain_mask,
            "point": point,
            "point_mask": point_mask,
            "eq_embed": self.cond_spec.eq_embed.clone() if self.cond_spec.eq_embed.numel() > 0 else torch.empty((0,), dtype=torch.float32),
        }
        return cond

    def __getitem__(self, idx):
        traj_id = idx // self.pairs_per_traj
        t = idx % self.pairs_per_traj
        u_t = self.u[traj_id, t]
        u_tp1 = self.u[traj_id, t + 1]
        nu = float(self.nu_vals[traj_id])
        forcing = self.forcing[traj_id]

        m, s = self.stats["mean"], self.stats["std"]
        u_t = (u_t - m) / s
        u_tp1 = (u_tp1 - m) / s

        x = torch.from_numpy(u_t).float().unsqueeze(-1)
        y = torch.from_numpy(u_tp1).float().unsqueeze(-1)

        if self.include_grid:
            g = torch.from_numpy(self.xcoord).float().unsqueeze(-1)
            x = torch.cat([x, g], dim=-1)

        cond = self._build_cond(nu, forcing)
        return x, y, cond


def load_GeneratedBurgers1D(
    hdf5_path: str,
    batch_size: int = 32,
    seed: int = 0,
    n_res: int = 128,
    timesteps: int = 41,
    n_train_traj: int = 200,
    n_test_traj: int = 50,
    include_grid: bool = True,
    normalize: bool = True,
    num_workers: int = 0,
):
    train_ds = GeneratedBurgers1D(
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
    )
    test_ds = GeneratedBurgers1D(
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
    )

    return (
        DataLoader(train_ds, batch_size, shuffle=True, drop_last=True, num_workers=num_workers),
        DataLoader(test_ds, batch_size, shuffle=False, num_workers=num_workers),
        train_ds.stats,
    )


def load_GeneratedBurgers1D_Unisolver(
    hdf5_path: str,
    batch_size: int = 32,
    seed: int = 0,
    n_res: int = 128,
    timesteps: int = 41,
    n_train_traj: int = 200,
    n_test_traj: int = 50,
    include_grid: bool = False,
    normalize: bool = True,
    num_workers: int = 0,
    dataset_name: Optional[str] = None,
    cond_registry_path: Optional[str] = None,
    eq_embed_path: Optional[str] = None,
    task: str = "one_step",
    num_query: int = 0,
    coord_norm: bool = False,
):
    train_ds = GeneratedBurgers1DUnisolver(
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
        task=task,
        dataset_name=dataset_name,
        cond_registry_path=cond_registry_path,
        eq_embed_path=eq_embed_path,
    )
    test_ds = GeneratedBurgers1DUnisolver(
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
        task=task,
        dataset_name=dataset_name,
        cond_registry_path=cond_registry_path,
        eq_embed_path=eq_embed_path,
    )

    return (
        DataLoader(train_ds, batch_size, shuffle=True, drop_last=True, num_workers=num_workers),
        DataLoader(test_ds, batch_size, shuffle=False, num_workers=num_workers),
        train_ds.stats,
    )


class GeneratedDiffusion1D(Dataset):
    """Generated 1D diffusion dataset (tensor + kappa field)."""

    def __init__(
        self,
        hdf5_path: str,
        split: str = "train",
        seed: int = 0,
        n_res: int = 128,
        timesteps: int = 41,
        n_train_traj: int = 200,
        n_test_traj: int = 50,
        include_grid: bool = True,
        normalize: bool = True,
        stats: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        assert split in ("train", "test")

        with h5py.File(hdf5_path, "r") as f:
            u = np.asarray(f["tensor"], dtype=np.float32)
            xcoord = np.asarray(f["x-coordinate"], dtype=np.float32)

        idx = np.linspace(0, u.shape[-1] - 1, n_res, dtype=np.int64)
        u = u[:, :, idx]
        xcoord = xcoord[idx]
        u = u[:, :timesteps, :]

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(u))
        train_ids = perm[:n_train_traj]
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]
        ids = train_ids if split == "train" else test_ids

        self.u = u[ids]
        self.include_grid = include_grid
        self.xcoord = xcoord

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

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        traj_id = idx // self.pairs_per_traj
        t = idx % self.pairs_per_traj
        u_t = self.u[traj_id, t]
        u_tp1 = self.u[traj_id, t + 1]

        m, s = self.stats["mean"], self.stats["std"]
        u_t = (u_t - m) / s
        u_tp1 = (u_tp1 - m) / s

        x = torch.from_numpy(u_t).float().unsqueeze(-1)
        y = torch.from_numpy(u_tp1).float().unsqueeze(-1)

        if self.include_grid:
            g = torch.from_numpy(self.xcoord).float().unsqueeze(-1)
            x = torch.cat([x, g], dim=-1)

        return x, y


@dataclass(frozen=True)
class GenDiffusionCondSpec:
    eq_id: int
    bc_type: int
    eq_embed: torch.Tensor


class GeneratedDiffusion1DUnisolver(Dataset):
    """Generated 1D diffusion dataset for Unisolver with kappa_tilde field."""

    def __init__(
        self,
        hdf5_path: str,
        split: str = "train",
        seed: int = 0,
        n_res: int = 128,
        timesteps: int = 41,
        n_train_traj: int = 200,
        n_test_traj: int = 50,
        include_grid: bool = False,
        normalize: bool = True,
        stats: Optional[Dict[str, float]] = None,
        task: str = "one_step",
        dataset_name: Optional[str] = None,
        cond_registry_path: Optional[str] = None,
        eq_embed_path: Optional[str] = None,
    ):
        super().__init__()
        assert split in ("train", "test")
        if task != "one_step":
            raise ValueError("GeneratedDiffusion1DUnisolver only supports one_step task")

        with h5py.File(hdf5_path, "r") as f:
            u = np.asarray(f["tensor"], dtype=np.float32)
            xcoord = np.asarray(f["x-coordinate"], dtype=np.float32)
            kappa_tilde = np.asarray(f["kappa_tilde"], dtype=np.float32)
            D_vals = np.asarray(f.get("D", np.zeros((u.shape[0],), dtype=np.float32)), dtype=np.float32)

        idx = np.linspace(0, u.shape[-1] - 1, n_res, dtype=np.int64)
        u = u[:, :, idx]
        xcoord = xcoord[idx]
        kappa_tilde = kappa_tilde[:, idx]
        u = u[:, :timesteps, :]

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(u))
        train_ids = perm[:n_train_traj]
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]
        ids = train_ids if split == "train" else test_ids

        self.u = u[ids]
        self.kappa_tilde = kappa_tilde[ids]
        self.D_vals = D_vals[ids]
        self.include_grid = include_grid
        self.xcoord = xcoord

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

        name = dataset_name or "gen_diffusion"
        rule = get_rule_for_dataset(
            dataset_name=name,
            path=hdf5_path,
            loader="dataloader.unisolver.load_GeneratedDiffusion1D_Unisolver",
            registry_path=cond_registry_path or "cond/pde_conditions.yaml",
            eq_id_enum=EqID,
            bc_enum=BCType,
        )
        eq_embed = get_eq_embed_for_rule(rule, eq_embed_path)
        self.cond_spec = GenDiffusionCondSpec(
            eq_id=int(rule.eq_id),
            bc_type=int(rule.bc_type),
            eq_embed=eq_embed,
        )

    def __len__(self):
        return self.length

    def _build_cond(self, D: float, kappa_tilde: np.ndarray) -> Dict[str, torch.Tensor]:
        eq_id = torch.tensor(self.cond_spec.eq_id, dtype=torch.long)
        bc_type = torch.tensor(self.cond_spec.bc_type, dtype=torch.long)
        domain = torch.tensor([0.0, 0.0, float(D)], dtype=torch.float32)
        domain_mask = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)

        point = torch.from_numpy(kappa_tilde).float().unsqueeze(-1)
        point_mask = torch.ones((point.shape[0],), dtype=torch.bool)

        cond = {
            "eq_id": eq_id,
            "bc_type": bc_type,
            "domain": domain,
            "domain_mask": domain_mask,
            "point": point,
            "point_mask": point_mask,
            "eq_embed": self.cond_spec.eq_embed.clone() if self.cond_spec.eq_embed.numel() > 0 else torch.empty((0,), dtype=torch.float32),
        }
        return cond

    def __getitem__(self, idx):
        traj_id = idx // self.pairs_per_traj
        t = idx % self.pairs_per_traj
        u_t = self.u[traj_id, t]
        u_tp1 = self.u[traj_id, t + 1]
        D = float(self.D_vals[traj_id])
        kappa_tilde = self.kappa_tilde[traj_id]

        m, s = self.stats["mean"], self.stats["std"]
        u_t = (u_t - m) / s
        u_tp1 = (u_tp1 - m) / s

        x = torch.from_numpy(u_t).float().unsqueeze(-1)
        y = torch.from_numpy(u_tp1).float().unsqueeze(-1)

        if self.include_grid:
            g = torch.from_numpy(self.xcoord).float().unsqueeze(-1)
            x = torch.cat([x, g], dim=-1)

        cond = self._build_cond(D, kappa_tilde)
        return x, y, cond


def load_GeneratedDiffusion1D(
    hdf5_path: str,
    batch_size: int = 32,
    seed: int = 0,
    n_res: int = 128,
    timesteps: int = 41,
    n_train_traj: int = 200,
    n_test_traj: int = 50,
    include_grid: bool = True,
    normalize: bool = True,
    num_workers: int = 0,
):
    train_ds = GeneratedDiffusion1D(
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
    )
    test_ds = GeneratedDiffusion1D(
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
    )

    return (
        DataLoader(train_ds, batch_size, shuffle=True, drop_last=True, num_workers=num_workers),
        DataLoader(test_ds, batch_size, shuffle=False, num_workers=num_workers),
        train_ds.stats,
    )


def load_GeneratedDiffusion1D_Unisolver(
    hdf5_path: str,
    batch_size: int = 32,
    seed: int = 0,
    n_res: int = 128,
    timesteps: int = 41,
    n_train_traj: int = 200,
    n_test_traj: int = 50,
    include_grid: bool = False,
    normalize: bool = True,
    num_workers: int = 0,
    dataset_name: Optional[str] = None,
    cond_registry_path: Optional[str] = None,
    eq_embed_path: Optional[str] = None,
    task: str = "one_step",
    num_query: int = 0,
    coord_norm: bool = False,
):
    train_ds = GeneratedDiffusion1DUnisolver(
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
        task=task,
        dataset_name=dataset_name,
        cond_registry_path=cond_registry_path,
        eq_embed_path=eq_embed_path,
    )
    test_ds = GeneratedDiffusion1DUnisolver(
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
        task=task,
        dataset_name=dataset_name,
        cond_registry_path=cond_registry_path,
        eq_embed_path=eq_embed_path,
    )

    return (
        DataLoader(train_ds, batch_size, shuffle=True, drop_last=True, num_workers=num_workers),
        DataLoader(test_ds, batch_size, shuffle=False, num_workers=num_workers),
        train_ds.stats,
    )


__all__ = [
    "GeneratedAdvection1D",
    "load_GeneratedAdvection1D",
    "GeneratedAdvection1DUnisolver",
    "load_GeneratedAdvection1D_Unisolver",
    "GeneratedBurgers1D",
    "load_GeneratedBurgers1D",
    "GeneratedBurgers1DUnisolver",
    "load_GeneratedBurgers1D_Unisolver",
    "GeneratedDiffusion1D",
    "load_GeneratedDiffusion1D",
    "GeneratedDiffusion1DUnisolver",
    "load_GeneratedDiffusion1D_Unisolver",
]
