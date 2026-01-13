#!/usr/bin/env python3
"""
Build eq_embed table using a local MiniLM model and cond/pde_conditions.yaml.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure repo root is importable when running from embeddings/
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _pick_device() -> str:
    try:
        import torch
    except Exception:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _read_yaml(path: Path):
    try:
        import yaml  # type: ignore
    except Exception as exc:
        raise ImportError("PyYAML is required to read pde_conditions.yaml") from exc
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _coerce_eq_id(eq_id) -> int:
    if eq_id is None:
        return -1
    if isinstance(eq_id, int):
        return int(eq_id)
    if isinstance(eq_id, str):
        if eq_id.isdigit():
            return int(eq_id)
        try:
            from cond import EqID

            if eq_id in EqID.__members__:
                return int(EqID[eq_id])
        except Exception:
            return -1
    return -1


def main() -> int:
    registry_path = Path(os.getenv("PDE_REGISTRY_PATH", "cond/pde_conditions.yaml"))
    out_path = Path(os.getenv("EQ_EMBED_OUT", "embeddings/eq_embed_minilm.npz"))
    model_path = os.getenv("MINILM_PATH", "/home/lgz/workspace/FactFormer/models/all-MiniLM-L6-v2")

    if not registry_path.exists():
        print(f"registry not found: {registry_path}")
        return 2
    if not Path(model_path).exists():
        print(f"minilm model not found: {model_path}")
        return 3

    data = _read_yaml(registry_path)
    rules = data.get("rules", [])
    if not isinstance(rules, list):
        print("registry rules must be a list")
        return 4

    eq_texts = []
    eq_ids = []
    seen = set()
    for r in rules:
        if not isinstance(r, dict):
            continue
        eq_text = r.get("eq_text")
        eq_id = r.get("eq_id")
        eq_id_int = _coerce_eq_id(eq_id)
        if not eq_text:
            if eq_id_int < 0:
                continue
            eq_text = f"eq_id:{eq_id_int}"
        if eq_text in seen:
            continue
        seen.add(eq_text)
        eq_texts.append(str(eq_text))
        eq_ids.append(eq_id_int)

    if not eq_texts:
        print("no eq_text found in registry rules")
        return 5

    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        print(f"missing deps: {exc}")
        print("try: pip install sentence-transformers")
        return 6

    device = _pick_device()
    print(f"loading MiniLM from {model_path} on {device}")
    model = SentenceTransformer(model_path, device=device)

    embeddings = model.encode(eq_texts, convert_to_numpy=True, normalize_embeddings=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np

    np.savez(out_path, eq_texts=np.array(eq_texts), eq_ids=np.array(eq_ids), embeddings=embeddings.astype("float32"))
    print(f"saved: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
