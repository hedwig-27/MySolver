"""Generate a small 1D viscous Burgers dataset with forcing field."""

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


def _sample_forcing(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    amps = rng.uniform(-0.5, 0.5, size=2)
    freqs = rng.integers(1, 4, size=2)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=2)
    f = np.zeros_like(x)
    for a, k, p in zip(amps, freqs, phases):
        f += a * np.sin(2.0 * np.pi * k * x + p)
    return f.astype(np.float32)


def _step_burgers(u: np.ndarray, nu: float, f: np.ndarray, dt: float, dx: float) -> np.ndarray:
    # Rusanov flux for convective term
    u_right = np.roll(u, -1)
    u_left = np.roll(u, 1)

    flux = 0.5 * u * u
    flux_right = 0.5 * u_right * u_right
    flux_left = 0.5 * u_left * u_left

    a_right = np.maximum(np.abs(u), np.abs(u_right))
    a_left = np.maximum(np.abs(u_left), np.abs(u))

    f_half_right = 0.5 * (flux + flux_right) - 0.5 * a_right * (u_right - u)
    f_half_left = 0.5 * (flux_left + flux) - 0.5 * a_left * (u - u_left)

    dudx = (f_half_right - f_half_left) / dx

    # diffusion term (centered)
    u_xx = (u_right - 2.0 * u + u_left) / (dx * dx)

    return u - dt * dudx + dt * (nu * u_xx + f)


def _simulate_burgers(
    *,
    x: np.ndarray,
    t: np.ndarray,
    nu: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    u = np.zeros((t.shape[0], x.shape[0]), dtype=np.float32)
    u[0] = _sample_initial_condition(x, rng)
    f = _sample_forcing(x, rng)

    for n in range(t.shape[0] - 1):
        u[n + 1] = _step_burgers(u[n], nu, f, dt, dx)
    return u, f


def _compute_residual(u: np.ndarray, nu: float, f: np.ndarray, dt: float, dx: float) -> Tuple[float, float]:
    ut = (u[1:] - u[:-1]) / dt
    u_x = (np.roll(u[1:], -1, axis=-1) - np.roll(u[1:], 1, axis=-1)) / (2.0 * dx)
    u_xx = (np.roll(u[1:], -1, axis=-1) - 2.0 * u[1:] + np.roll(u[1:], 1, axis=-1)) / (dx * dx)
    res = ut + u[1:] * u_x - (nu * u_xx + f[None, :])
    return float(np.mean(np.abs(res))), float(np.max(np.abs(res)))


def main() -> int:
    out_dir = Path("datasets/generated")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gen_burgers1d_v1.hdf5"

    rng = np.random.default_rng(1)
    num_traj = 1024
    n_res = 128
    timesteps = 41
    nu_min, nu_max = 0.002, 0.02

    x = np.linspace(0.0, 1.0, n_res, endpoint=False, dtype=np.float32)
    dx = float(x[1] - x[0])
    # conservative dt based on max nu and nominal velocity scale
    u_scale = 1.5
    dt_adv = 0.3 * dx / u_scale
    dt_diff = 0.2 * dx * dx / nu_max
    dt = min(dt_adv, dt_diff)
    t = (np.arange(timesteps, dtype=np.float32) * dt).astype(np.float32)

    tensor = np.zeros((num_traj, timesteps, n_res), dtype=np.float32)
    forcing = np.zeros((num_traj, n_res), dtype=np.float32)
    nu_vals = np.zeros((num_traj,), dtype=np.float32)

    for i in range(num_traj):
        nu = float(rng.uniform(nu_min, nu_max))
        u, f = _simulate_burgers(x=x, t=t, nu=nu, rng=rng)
        tensor[i] = u
        forcing[i] = f
        nu_vals[i] = nu

    mean_res, max_res = _compute_residual(tensor[0], float(nu_vals[0]), forcing[0], dt, dx)

    with h5py.File(out_path, "w") as f:
        f.create_dataset("tensor", data=tensor)
        f.create_dataset("x-coordinate", data=x)
        f.create_dataset("t-coordinate", data=t)
        f.create_dataset("forcing", data=forcing)
        f.create_dataset("nu", data=nu_vals)
        f.attrs["nu"] = float(np.mean(nu_vals))
        f.attrs["dt"] = dt
        f.attrs["dx"] = dx
        f.attrs["residual_mean_abs"] = mean_res
        f.attrs["residual_max_abs"] = max_res

    print(f"saved: {out_path}")
    print(f"residual mean abs: {mean_res:.6e}, max abs: {max_res:.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
