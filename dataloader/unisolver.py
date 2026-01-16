"""Unified Unisolver dataset loaders."""

from __future__ import annotations

from dataloader.legacy.burgers1d_unisolver_v1 import Burgers1DUnisolver, load_Burgers1D_Unisolver
from dataloader.legacy.advection1d_unisolver_v1 import Advection1DUnisolver, load_Advection1D_Unisolver
from dataloader.legacy.ds1d_unisolver_v1 import DS1DUnisolver, load_DS1D_Unisolver
from dataloader.generated import (
    GeneratedAdvection1DUnisolver,
    load_GeneratedAdvection1D_Unisolver,
    GeneratedBurgers1DUnisolver,
    load_GeneratedBurgers1D_Unisolver,
    GeneratedDiffusion1DUnisolver,
    load_GeneratedDiffusion1D_Unisolver,
)

__all__ = [
    "Burgers1DUnisolver",
    "load_Burgers1D_Unisolver",
    "Advection1DUnisolver",
    "load_Advection1D_Unisolver",
    "DS1DUnisolver",
    "load_DS1D_Unisolver",
    "GeneratedAdvection1DUnisolver",
    "load_GeneratedAdvection1D_Unisolver",
    "GeneratedBurgers1DUnisolver",
    "load_GeneratedBurgers1D_Unisolver",
    "GeneratedDiffusion1DUnisolver",
    "load_GeneratedDiffusion1D_Unisolver",
]
