"""Generate a small 1D diffusion dataset with spatially varying coefficient."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import h5py
import numpy as np


def _sample_initial_condition(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    amps = rng.uniform(0.2, 1.0, size=3)
    freqs = rng.integers(1, 4, size=3)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=3)
    u0 = np.zeros_like(x)
    for a, k, p in zip(amps, freqs, phases):
        u0 += a * np.sin(2.0 * np.pi * k * x + p)
    return u0.astype(np.float32)


def _sample_kappa_tilde(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    amps = rng.uniform(-0.2, 0.2, size=2)
    freqs = rng.integers(1, 4, size=2)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=2)
    k = np.zeros_like(x)
    for a, f, p in zip(amps, freqs, phases):
        k += a * np.sin(2.0 * np.pi * f * x + p)
    return k.astype(np.float32)


def _step_diffusion(u: np.ndarray, kappa: np.ndarray, dt: float, dx: float) -> np.ndarray:
    # compute flux with variable coefficient: (kappa * u_x)_x
    u_right = np.roll(u, -1)
    u_left = np.roll(u, 1)
    k_right = np.roll(kappa, -1)
    k_left = np.roll(kappa, 1)

    k_half_right = 0.5 * (kappa + k_right)
    k_half_left = 0.5 * (k_left + kappa)

    flux_right = k_half_right * (u_right - u) / dx
    flux_left = k_half_left * (u - u_left) / dx

    u_t = (flux_right - flux_left) / dx
    return u + dt * u_t


def _simulate_diffusion(
    *,
    x: np.ndarray,
    t: np.ndarray,
    D: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    kappa_tilde = _sample_kappa_tilde(x, rng)
    kappa = np.maximum(D + kappa_tilde, 0.0005)

    u = np.zeros((t.shape[0], x.shape[0]), dtype=np.float32)
    u[0] = _sample_initial_condition(x, rng)

    for n in range(t.shape[0] - 1):
        u[n + 1] = _step_diffusion(u[n], kappa, dt, dx)
    return u, kappa_tilde


def _compute_residual(u: np.ndarray, kappa: np.ndarray, dt: float, dx: float) -> Tuple[float, float]:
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
    out_dir = Path("datasets/generated")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gen_diffusion1d_v1.hdf5"

    rng = np.random.default_rng(2)
    num_traj = 1024
    n_res = 128
    timesteps = 41
    D_min, D_max = 0.002, 0.02

    x = np.linspace(0.0, 1.0, n_res, endpoint=False, dtype=np.float32)
    dx = float(x[1] - x[0])
    max_kappa = D_max + 0.2
    dt = 0.2 * dx * dx / max_kappa
    t = (np.arange(timesteps, dtype=np.float32) * dt).astype(np.float32)

    tensor = np.zeros((num_traj, timesteps, n_res), dtype=np.float32)
    kappa_tilde = np.zeros((num_traj, n_res), dtype=np.float32)
    D_vals = np.zeros((num_traj,), dtype=np.float32)

    for i in range(num_traj):
        D = float(rng.uniform(D_min, D_max))
        u, k_tilde = _simulate_diffusion(x=x, t=t, D=D, rng=rng)
        tensor[i] = u
        kappa_tilde[i] = k_tilde
        D_vals[i] = D

    kappa_full = D_vals[0] + kappa_tilde[0]
    mean_res, max_res = _compute_residual(tensor[0], kappa_full, dt, dx)

    with h5py.File(out_path, "w") as f:
        f.create_dataset("tensor", data=tensor)
        f.create_dataset("x-coordinate", data=x)
        f.create_dataset("t-coordinate", data=t)
        f.create_dataset("kappa_tilde", data=kappa_tilde)
        f.create_dataset("D", data=D_vals)
        f.attrs["D"] = float(np.mean(D_vals))
        f.attrs["dt"] = dt
        f.attrs["dx"] = dx
        f.attrs["residual_mean_abs"] = mean_res
        f.attrs["residual_max_abs"] = max_res

    print(f"saved: {out_path}")
    print(f"residual mean abs: {mean_res:.6e}, max abs: {max_res:.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
