"""Generate a small 1D advection dataset with velocity fields for Unisolver."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import h5py
import numpy as np


def _sample_velocity_field(x: np.ndarray, beta: float, amp: float, rng: np.random.Generator) -> np.ndarray:
    k1 = rng.integers(1, 4)
    k2 = rng.integers(1, 4)
    p1 = rng.uniform(0.0, 2.0 * np.pi)
    p2 = rng.uniform(0.0, 2.0 * np.pi)
    c = beta + amp * np.sin(2.0 * np.pi * k1 * x + p1) + 0.5 * amp * np.cos(2.0 * np.pi * k2 * x + p2)
    c = np.maximum(c, 0.05)
    return c.astype(np.float32)


def _sample_initial_condition(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    amps = rng.uniform(0.2, 1.0, size=3)
    freqs = rng.integers(1, 5, size=3)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=3)
    u0 = np.zeros_like(x)
    for a, k, p in zip(amps, freqs, phases):
        u0 += a * np.sin(2.0 * np.pi * k * x + p)
    return u0.astype(np.float32)


def _step_upwind(u: np.ndarray, c: np.ndarray, dt: float, dx: float) -> np.ndarray:
    # periodic boundary, c(x) >= 0 assumed
    u_left = np.roll(u, 1)
    return u - (dt / dx) * c * (u - u_left)


def _simulate_advection(
    *,
    x: np.ndarray,
    t: np.ndarray,
    beta: float,
    amp: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    c = _sample_velocity_field(x, beta, amp, rng)
    u = np.zeros((t.shape[0], x.shape[0]), dtype=np.float32)
    u[0] = _sample_initial_condition(x, rng)
    for n in range(t.shape[0] - 1):
        u[n + 1] = _step_upwind(u[n], c, dt, dx)
    return u, c


def _compute_residual(u: np.ndarray, c: np.ndarray, dt: float, dx: float) -> Tuple[float, float]:
    # Use forward difference in time and upwind in space
    ut = (u[1:] - u[:-1]) / dt
    ux = (u[1:] - np.roll(u[1:], 1, axis=-1)) / dx
    res = ut + c[None, :] * ux
    return float(np.mean(np.abs(res))), float(np.max(np.abs(res)))


def main() -> int:
    out_dir = Path("datasets/generated")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gen_advection1d_v1.hdf5"

    rng = np.random.default_rng(0)
    num_traj = 1024
    n_res = 128
    timesteps = 41
    beta_min, beta_max = 0.2, 1.0
    amp = 0.2

    x = np.linspace(0.0, 1.0, n_res, endpoint=False, dtype=np.float32)
    # CFL with max beta+amp to keep stable
    max_c = beta_max + 1.5 * amp
    dx = float(x[1] - x[0])
    dt = 0.4 * dx / max_c
    t = (np.arange(timesteps, dtype=np.float32) * dt).astype(np.float32)

    tensor = np.zeros((num_traj, timesteps, n_res), dtype=np.float32)
    velocity = np.zeros((num_traj, n_res), dtype=np.float32)
    velocity_tilde = np.zeros((num_traj, n_res), dtype=np.float32)
    beta_vals = np.zeros((num_traj,), dtype=np.float32)

    for i in range(num_traj):
        beta = float(rng.uniform(beta_min, beta_max))
        u, c = _simulate_advection(x=x, t=t, beta=beta, amp=amp, rng=rng)
        tensor[i] = u
        velocity[i] = c
        velocity_tilde[i] = c - beta
        beta_vals[i] = beta

    mean_res, max_res = _compute_residual(tensor[0], velocity[0], dt, dx)

    with h5py.File(out_path, "w") as f:
        f.create_dataset("tensor", data=tensor)
        f.create_dataset("x-coordinate", data=x)
        f.create_dataset("t-coordinate", data=t)
        f.create_dataset("velocity", data=velocity)
        f.create_dataset("velocity_tilde", data=velocity_tilde)
        f.create_dataset("beta", data=beta_vals)
        f.attrs["beta"] = float(np.mean(beta_vals))
        f.attrs["dt"] = dt
        f.attrs["dx"] = dx
        f.attrs["residual_mean_abs"] = mean_res
        f.attrs["residual_max_abs"] = max_res

    print(f"saved: {out_path}")
    print(f"residual mean abs: {mean_res:.6e}, max abs: {max_res:.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
