"""Unified FNO dataset loaders."""

from __future__ import annotations

from dataloader.legacy.burgers1d import Burgers1D, load_Burgers1D
from dataloader.legacy.advection1d import Advection1D, load_Advection1D
from dataloader.legacy.ds1d import DS1D, load_DS1D
from dataloader.legacy.ns2d import NS2D, load_NS2D
from dataloader.legacy.sw2d import SW2D, load_SW2D
from dataloader.generated import (
    GeneratedAdvection1D,
    load_GeneratedAdvection1D,
    GeneratedBurgers1D,
    load_GeneratedBurgers1D,
    GeneratedDiffusion1D,
    load_GeneratedDiffusion1D,
)

__all__ = [
    "Burgers1D",
    "load_Burgers1D",
    "Advection1D",
    "load_Advection1D",
    "DS1D",
    "load_DS1D",
    "NS2D",
    "load_NS2D",
    "SW2D",
    "load_SW2D",
    "GeneratedAdvection1D",
    "load_GeneratedAdvection1D",
    "GeneratedBurgers1D",
    "load_GeneratedBurgers1D",
    "GeneratedDiffusion1D",
    "load_GeneratedDiffusion1D",
]
