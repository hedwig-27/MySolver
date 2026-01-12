"""Utilities for reading experiment configuration files."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Dict


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Read a JSON or YAML config file and return a dictionary."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover - dependency issue
            raise ImportError(
                "PyYAML is required to parse YAML configs. Install via `pip install pyyaml`."
            ) from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Config file must define a dictionary structure: {path}")
    return data


def resolve_loader(dotted_path: str) -> Callable[..., Any]:
    """Resolve a dotted import path like 'pkg.module.func' to a callable."""
    if "." not in dotted_path:
        raise ValueError(f"Loader path must include a module: {dotted_path}")
    module_name, func_name = dotted_path.rsplit(".", 1)
    module = import_module(module_name)
    try:
        return getattr(module, func_name)
    except AttributeError as exc:
        raise AttributeError(f"Function '{func_name}' not found in module '{module_name}'") from exc
