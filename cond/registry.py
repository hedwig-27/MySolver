# cond_registry.py
# 条件注册表解析与生成，按数据集 name/path 规则返回一致的六字段条件。

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, List
import warnings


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
    eq_text: Optional[str]
    domain_schema: Sequence[str]
    domain_active: Sequence[str]
    domain_source: str
    domain_default: Sequence[float]
    point_source: str
    point_sources: Sequence[str]
    point_source_dims: Sequence[int]
    point_include_comp_mask: bool
    point_dim: int
    eq_embed_source: str
    eq_embed_dim: int
    warnings: bool


def load_registry(registry_path: str | Path) -> Dict[str, Any]:
    path = Path(registry_path)
    if not path.exists():
        raise FileNotFoundError(f"Condition registry not found: {path}")
    return _read_yaml(path)


def _normalize_list(value: Any, length: int, *, fill: float = 0.0) -> List[float]:
    if isinstance(value, (int, float)):
        return [float(value) for _ in range(length)]
    if isinstance(value, (list, tuple)):
        vals = [float(x) for x in value]
        if len(vals) < length:
            vals = vals + [float(fill)] * (length - len(vals))
        return vals[:length]
    return [float(fill) for _ in range(length)]


def _resolve_point_dims(
    sources: Sequence[str],
    dims: Sequence[int],
    *,
    domain_dim: int,
) -> List[int]:
    out: List[int] = []
    for idx, src in enumerate(sources):
        dim = dims[idx] if idx < len(dims) else 0
        if dim is None or dim <= 0:
            if src == "broadcast_domain":
                dim = domain_dim
            else:
                dim = 1
        out.append(int(dim))
    return out


def _build_rule(data: Dict[str, Any], defaults: Dict[str, Any], *, eq_id_enum, bc_enum) -> CondRule:
    eq_id = _to_enum_value(data.get("eq_id", defaults.get("eq_id", 0)), eq_id_enum)
    bc_type = _to_enum_value(data.get("bc_type", defaults.get("bc_type", 0)), bc_enum)
    eq_text = data.get("eq_text", defaults.get("eq_text"))

    defaults_domain = defaults.get("domain", {})
    domain_cfg = {**defaults_domain, **(data.get("domain", {}) or {})}
    domain_schema = domain_cfg.get("schema", defaults.get("domain_schema", [])) or []
    if not isinstance(domain_schema, list):
        domain_schema = list(domain_schema)
    domain_dim = len(domain_schema)
    domain_active = domain_cfg.get("active", defaults.get("domain_active", [])) or []
    if isinstance(domain_active, str):
        domain_active = [domain_active]
    domain_source = str(domain_cfg.get("source", "default"))
    domain_default = _normalize_list(domain_cfg.get("default", defaults.get("domain_default", 0.0)), domain_dim)

    defaults_point = defaults.get("point", {})
    point_cfg = {**defaults_point, **(data.get("point", {}) or {})}
    point_sources = point_cfg.get("sources")
    if point_sources is None:
        src = point_cfg.get("source", defaults.get("point_source", "boundary_mask"))
        point_sources = [src] if src is not None else []
    if isinstance(point_sources, str):
        point_sources = [point_sources]
    point_source = str(point_sources[0]) if point_sources else "none"
    point_dims = point_cfg.get("dims")
    if point_dims is None:
        point_dims = point_cfg.get("dim", 0)
    if isinstance(point_dims, (int, float)):
        point_dims = [int(point_dims) for _ in range(len(point_sources))]
    elif isinstance(point_dims, list):
        point_dims = [int(x) for x in point_dims]
    else:
        point_dims = [0 for _ in range(len(point_sources))]
    point_dims = _resolve_point_dims(point_sources, point_dims, domain_dim=domain_dim)
    point_include_comp_mask = bool(point_cfg.get("include_comp_mask", False))
    point_dim = int(sum(point_dims) * (2 if point_include_comp_mask else 1))

    eq_embed_source = str(data.get("eq_embed", {}).get("source", defaults.get("eq_embed_source", "model_mlp")))
    eq_embed_dim = int(data.get("eq_embed", {}).get("dim", defaults.get("eq_embed_dim", 0)))
    warnings = bool(data.get("warnings", defaults.get("warnings", True)))

    return CondRule(
        name_regex=data.get("name_regex"),
        path_regex=data.get("path_regex"),
        loader=data.get("loader"),
        eq_id=eq_id,
        bc_type=bc_type,
        eq_text=eq_text,
        domain_schema=domain_schema,
        domain_active=list(domain_active),
        domain_source=domain_source,
        domain_default=domain_default,
        point_source=point_source,
        point_sources=list(point_sources),
        point_source_dims=point_dims,
        point_include_comp_mask=point_include_comp_mask,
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


def _read_attr(path: str, key: str) -> Optional[float]:
    try:
        import h5py  # type: ignore
    except Exception:
        return None
    try:
        with h5py.File(path, "r") as f:
            if key in f.attrs:
                return float(f.attrs[key])
    except Exception:
        return None
    return None


def infer_domain_vector(rule: CondRule, *, path: str) -> Tuple[Sequence[float], Sequence[float]]:
    values = list(rule.domain_default)
    mask = [0.0 for _ in rule.domain_schema]
    active = set(rule.domain_active)

    def set_val(name: str, val: Optional[float]):
        if name not in rule.domain_schema:
            return
        idx = rule.domain_schema.index(name)
        if val is None:
            return
        values[idx] = float(val)
        mask[idx] = 1.0

    if rule.domain_source in ("attr_nu", "infer_nu"):
        val = _read_attr(path, "Nu") or _infer_nu_from_path(path)
        if "nu" in active or not active:
            set_val("nu", val)
    elif rule.domain_source in ("attr_beta", "infer_beta"):
        val = _read_attr(path, "beta") or _infer_beta_from_path(path)
        if "beta" in active or not active:
            set_val("beta", val)
    elif rule.domain_source == "default":
        for name in active:
            idx = rule.domain_schema.index(name)
            mask[idx] = 1.0
    else:
        for name in active:
            idx = rule.domain_schema.index(name)
            mask[idx] = 1.0

    if active:
        for name in active:
            if name in rule.domain_schema:
                idx = rule.domain_schema.index(name)
                if values[idx] != 0.0:
                    mask[idx] = 1.0
                elif mask[idx] == 0.0:
                    mask[idx] = 1.0

    return values, mask


def build_point_field(
    *,
    source: Optional[str] = None,
    sources: Optional[Sequence[str]] = None,
    source_dims: Optional[Sequence[int]] = None,
    include_comp_mask: bool = False,
    xcoord: Any,
    domain: Sequence[float],
    point_dim: Optional[int] = None,
):
    import numpy as np
    import torch
    if sources is None:
        if source is None:
            sources = []
        else:
            sources = [source]

    if point_dim is not None and point_dim <= 0:
        empty_point = torch.empty((0,), dtype=torch.float32)
        empty_mask = torch.empty((0,), dtype=torch.bool)
        return empty_point, empty_mask

    x = np.asarray(xcoord, dtype=np.float32)
    X = int(x.shape[0])
    if not sources:
        empty_point = torch.empty((0,), dtype=torch.float32)
        empty_mask = torch.empty((0,), dtype=torch.bool)
        return empty_point, empty_mask

    if source_dims is None:
        source_dims = [0 for _ in sources]

    fields = []
    masks = []
    for idx, src in enumerate(sources):
        dim = source_dims[idx] if idx < len(source_dims) else 0
        if dim <= 0:
            if src == "broadcast_domain":
                dim = len(domain)
            else:
                dim = 1

        if src == "none":
            base = torch.zeros((X, dim), dtype=torch.float32)
            comp_mask = torch.zeros((X, dim), dtype=torch.float32)
        elif src == "zeros":
            base = torch.zeros((X, dim), dtype=torch.float32)
            comp_mask = torch.zeros((X, dim), dtype=torch.float32)
        elif src == "grid":
            base = torch.from_numpy(x).float().unsqueeze(-1)
            if dim > 1:
                base = base.repeat(1, dim)
            base = base[:, :dim]
            comp_mask = torch.ones((X, dim), dtype=torch.float32)
        elif src == "broadcast_domain":
            dom = torch.tensor(domain, dtype=torch.float32).view(1, -1)
            if dom.shape[1] == dim:
                base = dom.repeat(X, 1)
            else:
                base = dom[:, :1].repeat(X, dim)
            comp_mask = torch.ones((X, dim), dtype=torch.float32)
        elif src == "boundary_mask":
            base = torch.zeros((X, dim), dtype=torch.float32)
            base[0, :] = 1.0
            base[-1, :] = 1.0
            comp_mask = torch.ones((X, dim), dtype=torch.float32)
        else:
            raise ValueError(f"Unknown point source '{src}'")

        fields.append(base)
        masks.append(comp_mask)

    point = torch.cat(fields, dim=-1)
    if include_comp_mask:
        point = torch.cat([point, torch.cat(masks, dim=-1)], dim=-1)

    point_mask = torch.ones((X,), dtype=torch.bool)
    return point, point_mask


_EQ_EMBED_CACHE: Dict[str, Dict[str, "torch.Tensor"]] = {}


def load_eq_embed_table(eq_embed_path: str | Path) -> Dict[str, "torch.Tensor"]:
    import numpy as np
    import torch

    path = str(eq_embed_path)
    if path in _EQ_EMBED_CACHE:
        return _EQ_EMBED_CACHE[path]

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"eq_embed file not found: {p}")

    data = np.load(p, allow_pickle=True)
    if "eq_texts" not in data or "embeddings" not in data:
        raise ValueError("eq_embed npz must contain eq_texts and embeddings")

    eq_texts = [str(x) for x in data["eq_texts"]]
    embeds = data["embeddings"].astype("float32")
    if embeds.ndim != 2 or embeds.shape[0] != len(eq_texts):
        raise ValueError("eq_embed embeddings shape mismatch with eq_texts")

    table: Dict[str, torch.Tensor] = {}
    for text, vec in zip(eq_texts, embeds):
        table[text] = torch.tensor(vec, dtype=torch.float32)

    if "eq_ids" in data:
        eq_ids = [int(x) for x in data["eq_ids"]]
        if len(eq_ids) == len(eq_texts):
            for eq_id, vec in zip(eq_ids, embeds):
                table[f"eq_id:{eq_id}"] = torch.tensor(vec, dtype=torch.float32)

    _EQ_EMBED_CACHE[path] = table
    return table


def get_eq_embed_for_rule(rule: CondRule, eq_embed_path: Optional[str | Path]) -> "torch.Tensor":
    import torch

    if not eq_embed_path:
        return torch.empty((0,), dtype=torch.float32)

    try:
        table = load_eq_embed_table(eq_embed_path)
    except FileNotFoundError:
        if rule.warnings:
            warnings.warn(f"eq_embed file missing: {eq_embed_path}", RuntimeWarning)
        return torch.empty((0,), dtype=torch.float32)

    if rule.eq_text and rule.eq_text in table:
        return table[rule.eq_text]

    key = f"eq_id:{rule.eq_id}"
    if key in table:
        return table[key]

    if rule.warnings:
        warnings.warn(f"eq_embed not found for eq_text='{rule.eq_text}' eq_id={rule.eq_id}", RuntimeWarning)
    return torch.empty((0,), dtype=torch.float32)
