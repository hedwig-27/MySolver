import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class SW2D(Dataset):
    """
    SW 2D dataset loader for UPS-style sample-per-group H5 files.

    File structure:
      - top-level groups: "0000"..."0999" (each group = one trajectory)
      - each group:
          - data: (T_full, H_full, W_full, C) float32
          - grid/t, grid/x, grid/y

    Key change in this version:
      - NORMALIZATION IS PER-CHANNEL: mean/std are vectors of shape (C,)
        (UPS-style: normalize along the channel dimension).
      - Grid channels (x,y) are NOT normalized (only the physical field channels).
    """

    def __init__(
        self,
        h5_path,
        split="train",
        seed=0,
        n_res=128,
        timesteps=101,          # SW in UPS table is 101 (no temporal downsample)
        n_train_traj=405,
        n_test_traj=10,
        include_grid=True,
        normalize=True,
        stats=None,
    ):
        super().__init__()
        assert split in ("train", "test")

        self.h5_path = h5_path
        self.include_grid = include_grid

        # read group list + base grids
        with h5py.File(h5_path, "r") as f:
            all_groups = sorted(list(f.keys()))
            if len(all_groups) == 0:
                raise ValueError(f"No groups found in {h5_path}")

            g0 = f[all_groups[0]]
            if "grid" not in g0:
                raise KeyError("Expected group['grid'] in SW .h5 file")
            grid0 = g0["grid"]
            if ("x" not in grid0) or ("y" not in grid0):
                raise KeyError("Expected group['grid']['x'] and group['grid']['y'] in SW .h5 file")

            x_full = np.asarray(grid0["x"], dtype=np.float32)  # (H_full,)
            y_full = np.asarray(grid0["y"], dtype=np.float32)  # (W_full,)

            # infer C from data
            d0 = f[all_groups[0]]["data"]
            if d0.ndim != 4:
                raise ValueError(f"Expected group['data'] to have 4 dims (T,H,W,C), got {d0.shape}")
            self.C = int(d0.shape[-1])

        # split trajectories
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(all_groups))
        train_ids = perm[:n_train_traj]
        test_ids = perm[n_train_traj:n_train_traj + n_test_traj]
        chosen = train_ids if split == "train" else test_ids

        self.group_names = [all_groups[i] for i in chosen]
        self.N = len(self.group_names)

        # spatial sampling indices -> n_res x n_res
        ix = np.linspace(0, len(x_full) - 1, n_res, dtype=np.int64)
        iy = np.linspace(0, len(y_full) - 1, n_res, dtype=np.int64)
        self.xcoord = x_full[ix]  # (n_res,)
        self.ycoord = y_full[iy]  # (n_res,)
        self._ix = ix
        self._iy = iy

        # SW: no temporal downsample in UPS (Table shows 101)
        self.reduced_resolution_t = 1
        self.timesteps = int(timesteps)

        # stats from TRAIN only (PER-CHANNEL mean/std)
        if normalize:
            if stats is None:
                mean, std = self._compute_train_stats_per_channel(
                    h5_path=h5_path,
                    group_names=[all_groups[i] for i in train_ids],
                    ix=ix,
                    iy=iy,
                    reduced_resolution_t=self.reduced_resolution_t,
                    timesteps=self.timesteps,
                    C=self.C,
                )
                # store as (C,) numpy arrays (UPS-style)
                self.stats = {"mean": mean, "std": std}
            else:
                # expect stats["mean"], stats["std"] shape (C,)
                self.stats = stats
        else:
            self.stats = {
                "mean": np.zeros((self.C,), dtype=np.float32),
                "std": np.ones((self.C,), dtype=np.float32),
            }

        # one-step pairs
        self.T = self.timesteps
        self.pairs_per_traj = self.T - 1
        self.length = self.N * self.pairs_per_traj

    @staticmethod
    def _compute_train_stats_per_channel(h5_path, group_names, ix, iy, reduced_resolution_t, timesteps, C, eps=1e-8):
        """
        UPS-aligned per-channel mean/std.
        - mean: per-channel average over (traj, time, H, W)
        - std : per-channel sample std (ddof=1), matching torch.std default (unbiased=True)
        """
        sum_c = np.zeros((C,), dtype=np.float64)
        sumsq_c = np.zeros((C,), dtype=np.float64)
        count = 0

        with h5py.File(h5_path, "r") as f:
            for gname in group_names:
                dset = f[gname]["data"]  # (T_full, H_full, W_full, C)
                u = np.asarray(dset[:, :, :, :], dtype=np.float32)

                # spatial sample
                u = u[:, ix, :, :]      # (T, n_res, W_full, C)
                u = u[:, :, iy, :]      # (T, n_res, n_res, C)

                # time sample then truncate
                u = u[::reduced_resolution_t, :, :, :]
                u = u[:timesteps, :, :, :]

                flat = u.reshape(-1, C).astype(np.float64)  # (N, C)
                sum_c += flat.sum(axis=0)
                sumsq_c += (flat ** 2).sum(axis=0)
                count += flat.shape[0]

        denom = max(count, 1)
        mean = (sum_c / denom).astype(np.float32)  # (C,)

        # population variance
        var_pop = (sumsq_c / denom) - (sum_c / denom) ** 2
        var_pop = np.maximum(var_pop, 0.0)

        # convert to sample variance (ddof=1) to match torch.std(unbiased=True)
        if count > 1:
            var = var_pop * (count / (count - 1))
        else:
            var = var_pop  # degenerate case

        std = np.sqrt(np.maximum(var, 0.0)).astype(np.float32)

        # match UPS' "std==0 -> 1" spirit + keep numerical stability
        std[std < eps] = 1.0

        return mean, std


    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        traj_id = idx // self.pairs_per_traj
        t = idx % self.pairs_per_traj
        gname = self.group_names[traj_id]

        with h5py.File(self.h5_path, "r") as f:
            dset = f[gname]["data"]  # (T_full, H_full, W_full, C)
            u = np.asarray(dset[:, :, :, :], dtype=np.float32)

            # spatial sample
            u = u[:, self._ix, :, :]      # (T_full, n_res, W_full, C)
            u = u[:, :, self._iy, :]      # (T_full, n_res, n_res, C)

            # time downsample + truncate
            u = u[::self.reduced_resolution_t, :, :, :]
            u = u[: self.timesteps, :, :, :]

        u_t = u[t]        # (H, W, C)
        u_tp1 = u[t + 1]  # (H, W, C)

        # per-channel normalize (broadcast over H,W)
        m = self.stats["mean"][None, None, :]  # (1,1,C)
        s = self.stats["std"][None, None, :]   # (1,1,C)
        u_t = (u_t - m) / s
        u_tp1 = (u_tp1 - m) / s

        x = torch.from_numpy(u_t).float()       # (H, W, C)
        y = torch.from_numpy(u_tp1).float()     # (H, W, C)

        if self.include_grid:
            # grid features: (H, W, 2)  (not normalized)
            gx = torch.from_numpy(self.xcoord).float().view(-1, 1).repeat(1, x.shape[1])
            gy = torch.from_numpy(self.ycoord).float().view(1, -1).repeat(x.shape[0], 1)
            g = torch.stack([gx, gy], dim=-1)   # (H, W, 2)
            x = torch.cat([x, g], dim=-1)       # (H, W, C+2)

        return x, y


def load_SW2D(
    h5_path,
    batch_size=4,
    seed=0,
    n_res=128,
    timesteps=101,
    n_train_traj=405,
    n_test_traj=10,
    include_grid=True,
    normalize=True,
    num_workers=2,
):
    train_ds = SW2D(
        h5_path, "train", seed,
        n_res, timesteps,
        n_train_traj, n_test_traj,
        include_grid, normalize, None
    )
    test_ds = SW2D(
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
