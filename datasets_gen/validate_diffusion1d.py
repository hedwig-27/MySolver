"""Validate generated diffusion dataset by checking PDE residual."""

from __future__ import annotations

from pathlib import Path
import h5py
import numpy as np


def _compute_residual(u: np.ndarray, kappa: np.ndarray, dt: float, dx: float) -> tuple[float, float]:
    ut = (u[1:] - u[:-1]) / dt
    u_right = np.roll(u[1:], -1, axis=-1)
    u_left = np.roll(u[1:], 1, axis=-1)
    k_right = np.roll(kappa, -1)
    k_left = np.roll(kappa, 1)
    k_half_right = 0.5 * (kappa + k_right)
    k_half_left = 0.5 * (k_left + kappa)
    flux_right = k_half_right[None, :] * (u_right - u[1:]) / dx
    flux_left = k_half_left[None, :] * (u[1:] - u_left) / dx
    rhs = (flux_right - flux_left) / dx
    res = ut - rhs
    return float(np.mean(np.abs(res))), float(np.max(np.abs(res)))


def main() -> int:
    path = Path("datasets/generated/gen_diffusion1d_v1.hdf5")
    if not path.exists():
        raise FileNotFoundError(path)

    with h5py.File(path, "r") as f:
        u = np.asarray(f["tensor"], dtype=np.float32)
        kappa_tilde = np.asarray(f["kappa_tilde"], dtype=np.float32)
        D = np.asarray(f["D"], dtype=np.float32)
        dt = float(f.attrs.get("dt", 0.0))
        dx = float(f.attrs.get("dx", 0.0))

    if dt <= 0.0 or dx <= 0.0:
        raise ValueError("Missing dt/dx attributes in dataset.")

    idx = np.random.default_rng(0).integers(0, u.shape[0], size=4)
    res_stats = []
    for i in idx:
        kappa_full = D[i] + kappa_tilde[i]
        mean_res, max_res = _compute_residual(u[i], kappa_full, dt, dx)
        res_stats.append((mean_res, max_res))

    mean_vals = [x[0] for x in res_stats]
    max_vals = [x[1] for x in res_stats]
    print(f"samples: {idx.tolist()}")
    print(f"mean residual abs: {np.mean(mean_vals):.6e}")
    print(f"max residual abs: {np.max(max_vals):.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
