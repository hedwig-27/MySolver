import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class DS1D(Dataset):
    """
    DS (Diff-Sorp) 1D dataset loader for UPS-style .h5 files.

    File structure (confirmed by inspect):
      - top-level groups: "0000"..."9999" (each is one trajectory)
      - each group contains:
          - data: (T, X, C) = (101, 1024, 1) float32
          - grid: group with keys ['t', 'x']
              - grid/t: (101,)
              - grid/x: (1024,)

    UPS-aligned behaviors (mirroring Burgers1D):
      - equispaced spatial sampling to n_res
      - time downsample: reduced_resolution_t = 5
      - truncate to timesteps (AFTER downsampling)
      - one-step pairs: u_t -> u_{t+1}
      - global normalize from train split only
    """

    def __init__(
        self,
        h5_path,
        split="train",
        seed=0,
        n_res=128,
        timesteps=21,          # AFTER downsampling (101 -> step5 -> 21)
        n_train_traj=4500,
        n_test_traj=1000,
        include_grid=True,
        normalize=True,
        stats=None,
    ):
        super().__init__()
        assert split in ("train", "test")

        self.h5_path = h5_path
        self.include_grid = include_grid

        # 1) read group names and the base grid (x)
        with h5py.File(h5_path, "r") as f:
            # group names are like "0000", "0001", ...
            all_groups = sorted(list(f.keys()))
            if len(all_groups) == 0:
                raise ValueError(f"No groups found in {h5_path}")

            # read x grid from the first group (all groups share the same grid in this dataset)
            g0 = f[all_groups[0]]
            if "grid" not in g0 or "x" not in g0["grid"]:
                raise KeyError("Expected group['grid']['x'] in DS .h5 file")
            xcoord_full = np.asarray(g0["grid"]["x"], dtype=np.float32)  # (X_full,)

        # 2) construct reproducible train/test split over trajectories (groups)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(all_groups))
        train_ids = perm[:n_train_traj]
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]
        chosen = train_ids if split == "train" else test_ids

        self.group_names = [all_groups[i] for i in chosen]  # length = N_split
        self.N = len(self.group_names)

        # 3) spatial sampling indices (apply to x and u)
        idx = np.linspace(0, len(xcoord_full) - 1, n_res, dtype=np.int64)
        self.xcoord = xcoord_full[idx]  # (n_res,)

        # 4) time downsample settings
        self.reduced_resolution_t = 5  # UPS for DS matches ADV/Burgers family
        self.timesteps = timesteps

        # 5) compute normalization stats from TRAIN split only (same idea as Burgers1D)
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

        # 6) length info for one-step pairs
        # After downsample and truncate, effective T is timesteps
        self.T = timesteps
        self.X = n_res
        self.pairs_per_traj = self.T - 1
        self.length = self.N * self.pairs_per_traj

        # store indices for fast slicing
        self._x_idx = idx

    @staticmethod
    def _compute_train_stats(h5_path, group_names, x_idx, reduced_resolution_t, timesteps):
        """
        Compute global mean/std over TRAIN trajectories only, after applying the same
        spatial sampling + time downsample + truncation as __getitem__ will use.
        """
        # stream over groups to avoid loading everything into RAM
        count = 0
        sum_ = 0.0
        sumsq = 0.0

        with h5py.File(h5_path, "r") as f:
            for gname in group_names:
                dset = f[gname]["data"]  # (T_full, X_full, C)
                # apply spatial sampling and time downsample
                u = np.asarray(dset[:, x_idx, :], dtype=np.float32)  # (T_full, n_res, 1)
                u = u[::reduced_resolution_t, :, :]                  # downsample time
                u = u[:timesteps, :, :]                               # truncate
                # accumulate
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

    def __getitem__(self, idx):
        traj_id = idx // self.pairs_per_traj
        t = idx % self.pairs_per_traj
        gname = self.group_names[traj_id]

        # load one trajectory on-demand (keeps memory small)
        with h5py.File(self.h5_path, "r") as f:
            dset = f[gname]["data"]  # (T_full, X_full, 1)
            # spatial sampling first, then time downsample, then truncate
            u = np.asarray(dset[:, self._x_idx, :], dtype=np.float32)  # (T_full, X, 1)
            u = u[::self.reduced_resolution_t, :, :]                   # (T_ds, X, 1)
            u = u[: self.timesteps, :, :]                              # (T, X, 1)

        # pick (t, t+1) frames -> each is (X, 1)
        u_t = u[t]        # (X, 1)
        u_tp1 = u[t + 1]  # (X, 1)

        # normalize
        m, s = self.stats["mean"], self.stats["std"]
        u_t = (u_t - m) / s
        u_tp1 = (u_tp1 - m) / s

        # convert to torch
        x = torch.from_numpy(u_t).float()     # already (X, 1)
        y = torch.from_numpy(u_tp1).float()   # already (X, 1)

        # optionally concat grid => (X, 2)
        if self.include_grid:
            g = torch.from_numpy(self.xcoord).float().unsqueeze(-1)  # (X, 1)
            x = torch.cat([x, g], dim=-1)

        return x, y


def load_DS1D(
    h5_path,
    batch_size=32,
    seed=0,
    n_res=128,
    timesteps=21,
    n_train_traj=4500,
    n_test_traj=1000,
    include_grid=True,
    normalize=True,
    num_workers=0,
):
    train_ds = DS1D(
        h5_path, "train", seed,
        n_res, timesteps,
        n_train_traj, n_test_traj,
        include_grid, normalize, None
    )
    test_ds = DS1D(
        h5_path, "test", seed,
        n_res, timesteps,
        n_train_traj, n_test_traj,
        include_grid, normalize, train_ds.stats
    )

    return (
        DataLoader(train_ds, batch_size, shuffle=True, drop_last=True, num_workers=num_workers),
        DataLoader(test_ds, batch_size, shuffle=False, num_workers=num_workers),
        train_ds.stats,
    )
