"""Validate generated 1D advection dataset by checking PDE residual."""

from __future__ import annotations

from pathlib import Path
import h5py
import numpy as np


def _compute_residual(u: np.ndarray, c: np.ndarray, dt: float, dx: float) -> tuple[float, float]:
    ut = (u[1:] - u[:-1]) / dt
    ux = (u[1:] - np.roll(u[1:], 1, axis=-1)) / dx
    res = ut + c[None, :] * ux
    return float(np.mean(np.abs(res))), float(np.max(np.abs(res)))


def main() -> int:
    path = Path("datasets/generated/gen_advection1d_v1.hdf5")
    if not path.exists():
        raise FileNotFoundError(path)

    with h5py.File(path, "r") as f:
        u = np.asarray(f["tensor"], dtype=np.float32)
        c_full = np.asarray(f["velocity"], dtype=np.float32)
        if "velocity_tilde" in f and "beta" in f:
            beta = np.asarray(f["beta"], dtype=np.float32).reshape(-1, 1)
            c_tilde = np.asarray(f["velocity_tilde"], dtype=np.float32)
            c_full = beta + c_tilde
        dt = float(f.attrs.get("dt", 0.0))
        dx = float(f.attrs.get("dx", 0.0))

    if dt <= 0.0 or dx <= 0.0:
        raise ValueError("Missing dt/dx attributes in dataset.")

    idx = np.random.default_rng(0).integers(0, u.shape[0], size=4)
    res_stats = []
    for i in idx:
        mean_res, max_res = _compute_residual(u[i], c_full[i], dt, dx)
        res_stats.append((mean_res, max_res))

    mean_vals = [x[0] for x in res_stats]
    max_vals = [x[1] for x in res_stats]
    print(f"samples: {idx.tolist()}")
    print(f"mean residual abs: {np.mean(mean_vals):.6e}")
    print(f"max residual abs: {np.max(max_vals):.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
