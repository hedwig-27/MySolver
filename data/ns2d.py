import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional


class NS2D(Dataset):
    """
    NS2D loader for PDEBench-like files.

    File structure (top-level datasets):
      - Vx, Vy, density, pressure: (Ntraj, T, H, W) float32
      - x-coordinate: (W,) or (H,) float32
      - y-coordinate: (H,) or (W,) float32
      - t-coordinate: (T+1,) (sometimes)

    Task: one-step prediction u_t -> u_{t+1}
    Input: [Vx, Vy, density, pressure] (+ grid x,y if include_grid=True)
    Output: [Vx, Vy, density, pressure]
    Normalization: per-channel mean/std computed over TRAIN split only (ddof=1).
    """

    VARS = ("Vx", "Vy", "density", "pressure")

    def __init__(
        self,
        h5_path: str,
        split: str = "train",
        seed: int = 0,
        timesteps: Optional[int] = None,       # default: use file T
        n_res: Optional[int] = None,           # default: use file H/W; if given, uniform subsample
        n_train_traj: int = 4500,
        n_test_traj: int = 1000,
        reduced_resolution_t: int = 1,         # time downsample stride
        include_grid: bool = True,
        normalize: bool = True,
        stats: Optional[dict] = None,
    ):
        super().__init__()
        assert split in ("train", "test")
        self.h5_path = h5_path
        self.include_grid = include_grid
        self.reduced_resolution_t = int(reduced_resolution_t)

        # Read metadata (Ntraj, T, H, W) + coords
        with h5py.File(h5_path, "r") as f:
            # sanity
            for k in self.VARS:
                if k not in f:
                    raise KeyError(f"Missing '{k}' in {h5_path}. Found keys: {list(f.keys())}")

            vx = f[self.VARS[0]]
            if vx.ndim != 4:
                raise ValueError(f"Expected {self.VARS[0]} shape (Ntraj,T,H,W), got {vx.shape}")

            self.N_all, self.T_full, self.H_full, self.W_full = map(int, vx.shape)

            # coords
            if "x-coordinate" not in f or "y-coordinate" not in f:
                raise KeyError("Expected 'x-coordinate' and 'y-coordinate' in PDEBench-like NS2D file.")
            x_full = np.asarray(f["x-coordinate"][()], dtype=np.float32)  # (W,) typically
            y_full = np.asarray(f["y-coordinate"][()], dtype=np.float32)  # (H,) typically

        # spatial subsample indices
        if n_res is None:
            self._ix = np.arange(self.H_full, dtype=np.int64)
            self._iy = np.arange(self.W_full, dtype=np.int64)
        else:
            n_res = int(n_res)
            self._ix = np.linspace(0, self.H_full - 1, n_res, dtype=np.int64)
            self._iy = np.linspace(0, self.W_full - 1, n_res, dtype=np.int64)

        # coords after subsample
        self.ycoord = y_full[self._ix]  # (H,)
        self.xcoord = x_full[self._iy]  # (W,)

        # time steps after downsample
        if timesteps is None:
            self.timesteps = min(self.T_full // self.reduced_resolution_t, self.T_full)  # safe
        else:
            self.timesteps = int(timesteps)
        if self.timesteps < 2:
            raise ValueError("timesteps must be >= 2 for one-step prediction.")

        # split trajectories (random, like your SW2D)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(self.N_all)
        if n_train_traj + n_test_traj > self.N_all:
            raise ValueError(f"n_train_traj+n_test_traj > total trajectories ({self.N_all}).")

        train_ids = perm[:n_train_traj]
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]
        self.traj_ids = train_ids if split == "train" else test_ids

        # channels
        self.C = 4

        # stats
        if normalize:
            if stats is None:
                mean, std = self._compute_train_stats_per_channel(
                    h5_path=self.h5_path,
                    traj_ids=train_ids,
                    ix=self._ix,
                    iy=self._iy,
                    reduced_resolution_t=self.reduced_resolution_t,
                    timesteps=self.timesteps,
                    eps=1e-8,
                )
                self.stats = {"mean": mean, "std": std}
            else:
                self.stats = stats
        else:
            self.stats = {
                "mean": np.zeros((self.C,), dtype=np.float32),
                "std": np.ones((self.C,), dtype=np.float32),
            }

        # one-step pairs across time for each trajectory
        self.pairs_per_traj = self.timesteps - 1
        self.length = len(self.traj_ids) * self.pairs_per_traj

    @classmethod
    def _read_u_stack(cls, f: h5py.File, traj_id: int, ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
        """Read one trajectory and stack vars into (T, H, W, C)."""
        fields = []
        for name in cls.VARS:
            arr = np.asarray(f[name][traj_id], dtype=np.float32)  # (T, H, W)
            arr = arr[:, ix, :]                                   # (T, Hs, W)
            arr = arr[:, :, iy]                                   # (T, Hs, Ws)
            fields.append(arr)
        u = np.stack(fields, axis=-1)                             # (T, Hs, Ws, C)
        return u

    @classmethod
    def _compute_train_stats_per_channel(
        cls,
        h5_path: str,
        traj_ids: np.ndarray,
        ix: np.ndarray,
        iy: np.ndarray,
        reduced_resolution_t: int,
        timesteps: int,
        eps: float = 1e-8,
    ):
        """
        Per-channel mean/std over TRAIN split only, axes: (traj, time, H, W).
        std uses ddof=1 (sample std) to match torch.std(unbiased=True).
        """
        C = 4
        sum_c = np.zeros((C,), dtype=np.float64)
        sumsq_c = np.zeros((C,), dtype=np.float64)
        count = 0

        with h5py.File(h5_path, "r") as f:
            for tid in traj_ids:
                u = cls._read_u_stack(f, int(tid), ix, iy)  # (T, H, W, C)
                u = u[::reduced_resolution_t]
                u = u[:timesteps]

                flat = u.reshape(-1, C).astype(np.float64)  # (N, C)
                sum_c += flat.sum(axis=0)
                sumsq_c += (flat ** 2).sum(axis=0)
                count += flat.shape[0]

        denom = max(count, 1)
        mean = (sum_c / denom).astype(np.float32)

        var_pop = (sumsq_c / denom) - (sum_c / denom) ** 2
        var_pop = np.maximum(var_pop, 0.0)

        if count > 1:
            var = var_pop * (count / (count - 1))  # ddof=1
        else:
            var = var_pop

        std = np.sqrt(np.maximum(var, 0.0)).astype(np.float32)
        std[std < eps] = 1.0
        return mean, std

    def __len__(self):
        return self.length

    def __getitem__(self, idx: int):
        traj_local = idx // self.pairs_per_traj
        t = idx % self.pairs_per_traj
        traj_id = int(self.traj_ids[traj_local])

        with h5py.File(self.h5_path, "r") as f:
            u = self._read_u_stack(f, traj_id, self._ix, self._iy)  # (T, H, W, C)

        u = u[:: self.reduced_resolution_t]
        u = u[: self.timesteps]

        u_t = u[t]        # (H, W, C)
        u_tp1 = u[t + 1]  # (H, W, C)

        # per-channel normalize
        m = self.stats["mean"][None, None, :]  # (1,1,C)
        s = self.stats["std"][None, None, :]   # (1,1,C)
        u_t = (u_t - m) / s
        u_tp1 = (u_tp1 - m) / s

        x = torch.from_numpy(u_t).float()      # (H,W,C)
        y = torch.from_numpy(u_tp1).float()    # (H,W,C)

        if self.include_grid:
            # grid (not normalized): (H,W,2) where [:,:,0]=x, [:,:,1]=y
            gx = torch.from_numpy(self.xcoord).float().view(1, -1).repeat(x.shape[0], 1)
            gy = torch.from_numpy(self.ycoord).float().view(-1, 1).repeat(1, x.shape[1])
            g = torch.stack([gx, gy], dim=-1)  # (H,W,2)
            x = torch.cat([x, g], dim=-1)      # (H,W,C+2)

        return x, y


def load_NS2D(
    h5_path: str,
    batch_size: int = 4,
    seed: int = 0,
    timesteps: Optional[int] = 21,
    n_res: Optional[int] = 128,
    n_train_traj: int = 4500,
    n_test_traj: int = 1000,
    reduced_resolution_t: int = 1,
    include_grid: bool = True,
    normalize: bool = True,
    num_workers: int = 2,
):
    train_ds = NS2D(
        h5_path=h5_path,
        split="train",
        seed=seed,
        timesteps=timesteps,
        n_res=n_res,
        n_train_traj=n_train_traj,
        n_test_traj=n_test_traj,
        reduced_resolution_t=reduced_resolution_t,
        include_grid=include_grid,
        normalize=normalize,
        stats=None,
    )
    test_ds = NS2D(
        h5_path=h5_path,
        split="test",
        seed=seed,
        timesteps=timesteps,
        n_res=n_res,
        n_train_traj=n_train_traj,
        n_test_traj=n_test_traj,
        reduced_resolution_t=reduced_resolution_t,
        include_grid=include_grid,
        normalize=normalize,
        stats=train_ds.stats,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers
    )
    return train_loader, test_loader, train_ds.stats
