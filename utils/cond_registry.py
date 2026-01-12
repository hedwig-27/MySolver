# cond_registry.py
# 条件注册表解析与生成，按数据集 name/path 规则返回一致的六字段条件。

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple


def _read_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise ImportError("PyYAML is required for condition registry.") from exc
    text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("Condition registry must be a dict.")
    return data


def _to_enum_value(val: Any, enum_cls) -> int:
    if isinstance(val, enum_cls):
        return int(val)
    if isinstance(val, str):
        if val.isdigit():
            return int(val)
        try:
            return int(enum_cls[val])
        except KeyError as exc:
            raise KeyError(f"Unknown enum key '{val}' for {enum_cls.__name__}") from exc
    return int(val)


def _infer_nu_from_path(hdf5_path: str) -> Optional[float]:
    name = hdf5_path.replace("\\", "/").split("/")[-1]
    m = re.search(r"(?:Nu|nu)([0-9]*\.?[0-9]+(?:e-?\d+)?)", name)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def _infer_beta_from_path(hdf5_path: str) -> Optional[float]:
    name = hdf5_path.replace("\\", "/").split("/")[-1]
    m = re.search(r"(?:beta|Beta)([0-9]*\.?[0-9]+(?:e-?\d+)?)", name)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def _match_regex(pattern: Optional[str], value: str) -> bool:
    if pattern is None:
        return True
    return re.search(pattern, value) is not None


@dataclass
class CondRule:
    name_regex: Optional[str]
    path_regex: Optional[str]
    loader: Optional[str]
    eq_id: int
    bc_type: int
    domain_source: str
    domain_default: Sequence[float]
    point_source: str
    point_dim: int
    eq_embed_source: str
    eq_embed_dim: int
    warnings: bool


def load_registry(registry_path: str | Path) -> Dict[str, Any]:
    path = Path(registry_path)
    if not path.exists():
        raise FileNotFoundError(f"Condition registry not found: {path}")
    return _read_yaml(path)


def _build_rule(data: Dict[str, Any], defaults: Dict[str, Any], *, eq_id_enum, bc_enum) -> CondRule:
    eq_id = _to_enum_value(data.get("eq_id", defaults.get("eq_id", 0)), eq_id_enum)
    bc_type = _to_enum_value(data.get("bc_type", defaults.get("bc_type", 0)), bc_enum)

    domain_cfg = data.get("domain", {})
    domain_source = str(domain_cfg.get("source", "default"))
    domain_default = domain_cfg.get("default", defaults.get("domain_default", 0.0))
    if isinstance(domain_default, (int, float)):
        domain_default = [float(domain_default)]
    else:
        domain_default = [float(x) for x in domain_default]

    point_cfg = data.get("point", {})
    point_source = str(point_cfg.get("source", defaults.get("point_source", "boundary_mask")))
    point_dim = int(point_cfg.get("dim", defaults.get("point_dim", 1)))

    eq_embed_source = str(data.get("eq_embed", {}).get("source", defaults.get("eq_embed_source", "model_mlp")))
    eq_embed_dim = int(data.get("eq_embed", {}).get("dim", defaults.get("eq_embed_dim", 0)))
    warnings = bool(data.get("warnings", defaults.get("warnings", True)))

    return CondRule(
        name_regex=data.get("name_regex"),
        path_regex=data.get("path_regex"),
        loader=data.get("loader"),
        eq_id=eq_id,
        bc_type=bc_type,
        domain_source=domain_source,
        domain_default=domain_default,
        point_source=point_source,
        point_dim=point_dim,
        eq_embed_source=eq_embed_source,
        eq_embed_dim=eq_embed_dim,
        warnings=warnings,
    )


def get_rule_for_dataset(
    *,
    dataset_name: str,
    path: str,
    loader: Optional[str],
    registry_path: str | Path,
    eq_id_enum,
    bc_enum,
) -> CondRule:
    registry = load_registry(registry_path)
    defaults = registry.get("defaults", {})
    rules = registry.get("rules", [])
    if not isinstance(rules, list):
        raise ValueError("Condition registry 'rules' must be a list.")

    for r in rules:
        if not isinstance(r, dict):
            continue
        if not _match_regex(r.get("name_regex"), dataset_name):
            continue
        if not _match_regex(r.get("path_regex"), path):
            continue
        if r.get("loader") and loader and r.get("loader") != loader:
            continue
        return _build_rule(r, defaults, eq_id_enum=eq_id_enum, bc_enum=bc_enum)

    # fallback to defaults-only rule
    return _build_rule({}, defaults, eq_id_enum=eq_id_enum, bc_enum=bc_enum)


def infer_domain_value(rule: CondRule, *, path: str) -> Sequence[float]:
    if rule.domain_source == "infer_nu":
        val = _infer_nu_from_path(path)
        return [float(val) if val is not None else float(rule.domain_default[0])]
    if rule.domain_source == "infer_beta":
        val = _infer_beta_from_path(path)
        return [float(val) if val is not None else float(rule.domain_default[0])]
    return list(rule.domain_default)


def build_point_field(
    *,
    source: str,
    xcoord: Any,
    domain: Sequence[float],
    point_dim: int,
):
    import numpy as np
    import torch

    if point_dim <= 0:
        return None, None

    x = np.asarray(xcoord, dtype=np.float32)
    X = int(x.shape[0])

    if source == "none":
        return None, None

    if source == "grid":
        base = torch.from_numpy(x).float().unsqueeze(-1)  # (X,1)
        if point_dim > 1:
            base = base.repeat(1, point_dim)
        point = base[:, :point_dim]
    elif source == "broadcast_domain":
        dom = torch.tensor(domain, dtype=torch.float32).view(1, -1)
        if dom.shape[1] == point_dim:
            point = dom.repeat(X, 1)
        else:
            point = dom[:, :1].repeat(X, point_dim)
    elif source == "boundary_mask":
        point = torch.zeros((X, point_dim), dtype=torch.float32)
        point[0, :] = 1.0
        point[-1, :] = 1.0
    else:
        raise ValueError(f"Unknown point source '{source}'")

    point_mask = torch.ones((X,), dtype=torch.bool)
    return point, point_mask
