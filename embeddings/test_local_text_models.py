#!/usr/bin/env python3
"""
Quick sanity checks for local text models (roberta-base, MiniLM).
"""

from __future__ import annotations

import os
import sys


def _pick_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
    except Exception:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_roberta(model_path: str, text: str, device: str) -> None:
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:
        print(f"[roberta] missing deps: {exc}")
        return

    print(f"[roberta] loading: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True)
    model.to(device)
    model.eval()

    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
    last_hidden = outputs.last_hidden_state
    cls = last_hidden[:, 0, :]

    print(f"[roberta] last_hidden shape: {tuple(last_hidden.shape)}")
    print(f"[roberta] cls shape: {tuple(cls.shape)} mean={cls.mean().item():.6f}")


def test_minilm(model_path: str, text: str, device: str) -> None:
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        print(f"[minilm] missing deps: {exc}")
        print("[minilm] try: pip install sentence-transformers")
        return

    print(f"[minilm] loading: {model_path}")
    model = SentenceTransformer(model_path, device=device)
    emb = model.encode([text], convert_to_numpy=True, normalize_embeddings=False)
    print(f"[minilm] embedding shape: {emb.shape} mean={emb.mean():.6f}")


def main() -> int:
    roberta_path = os.getenv("ROBERTA_PATH", "/home/lgz/workspace/UPS/roberta-base")
    minilm_path = os.getenv("MINILM_PATH", "/home/lgz/workspace/FactFormer/models/all-MiniLM-L6-v2")
    text = os.getenv("TEST_TEXT", "u_t + u_x = 0 (advection equation).")
    device = _pick_device(os.getenv("TEST_DEVICE", "auto"))
    print(f"[device] {device}")

    if roberta_path:
        if not os.path.exists(roberta_path):
            print(f"[roberta] path not found: {roberta_path}")
        else:
            test_roberta(roberta_path, text, device)

    if minilm_path:
        if not os.path.exists(minilm_path):
            print(f"[minilm] path not found: {minilm_path}")
        else:
            test_minilm(minilm_path, text, device)

    if not roberta_path and not minilm_path:
        print("No model paths provided (set ROBERTA_PATH/MINILM_PATH).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
