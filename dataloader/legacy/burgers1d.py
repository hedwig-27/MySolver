import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class Burgers1D(Dataset):
    """
    UPS-aligned (meaningful parts only):
      - equispaced spatial sampling to 128
      - time downsample: reduced_resolution_t = 5
      - one-step pairs: u_t -> u_{t+1}
      - global normalize from train set
    """

    def __init__(
        self,
        hdf5_path,
        split="train",
        seed=0,
        n_res=128,
        timesteps=41,          # AFTER downsampling
        n_train_traj=4500,
        n_test_traj=1000,
        include_grid=True,
        normalize=True,
        stats=None,
    ):
        super().__init__()
        assert split in ("train", "test")

        with h5py.File(hdf5_path, "r") as f:
            u = np.asarray(f["tensor"], dtype=np.float32)   # (N, T, X)
            xcoord = np.asarray(f["x-coordinate"], dtype=np.float32)

        # spatial sampling
        idx = np.linspace(0, u.shape[-1] - 1, n_res, dtype=np.int64)
        u = u[:, :, idx]
        xcoord = xcoord[idx]

        # UPS time downsample
        reduced_resolution_t = 5
        u = u[:, ::reduced_resolution_t, :]

        # truncate to desired timesteps
        u = u[:, :timesteps, :]

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(u))
        train_ids = perm[:n_train_traj]
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]
        ids = train_ids if split == "train" else test_ids

        self.u = u[ids]  # (Nsplit, T, X)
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


def load_Burgers1D(
    hdf5_path,
    batch_size=32,
    seed=0,
    n_res=128,
    timesteps=41,
    n_train_traj=4500,
    n_test_traj=1000,
    include_grid=True,
    normalize=True,
    num_workers=0,
):
    train_ds = Burgers1D(
        hdf5_path, "train", seed,
        n_res, timesteps,
        n_train_traj, n_test_traj,
        include_grid, normalize, None
    )
    test_ds = Burgers1D(
        hdf5_path, "test", seed,
        n_res, timesteps,
        n_train_traj, n_test_traj,
        include_grid, normalize, train_ds.stats
    )

    return (
        DataLoader(train_ds, batch_size, shuffle=True, drop_last=True),
        DataLoader(test_ds, batch_size, shuffle=False),
        train_ds.stats,
    )
