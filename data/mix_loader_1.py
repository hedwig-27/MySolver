# mix_loader.py
#
# Enhanced MixLoader for Unisolver-style multi-dataset training.
#
# Goals:
#   1) Mix multiple PyTorch DataLoaders by (normalized) weights.
#   2) ALWAYS output a unified 4-tuple:
#        (x, y, cond, meta)
#      where:
#        - x, y are tensors
#        - cond is a dict OR None (trainer will ensure defaults)
#        - meta is a dict that at least contains:
#            meta["dataset_id"], meta["dataset_name"]
#   3) Robust to underlying loaders yielding:
#        (x, y)
#        (x, y, cond)
#        (x, y, cond, meta)
#   4) Deterministic sampling if seed is provided.
#
# Optional (future-proofing for point-wise conditions):
#   - DatasetStream can carry an optional collate_fn; you can pass it when you build the
#     DataLoader for that stream (PyTorch DataLoader already applies collate_fn), so MixLoader
#     does not need to re-collate. We keep the field here for clarity/metadata.
#
# This file is designed to be compatible with your train_mix.py / train_mix_1.py usage:
#   from mix_loader import MixLoader, DatasetStream

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader


@dataclass
class DatasetStream:
    """
    A named stream of batches for mixing.

    Attributes:
      - name: human-readable dataset name
      - loader: PyTorch DataLoader
      - weight: sampling weight (will be normalized)
      - dataset_id: integer id used to index stats_map, etc.
      - collate_fn: optional reference (informational). Collation is handled by loader itself.
    """
    name: str
    loader: DataLoader
    weight: float
    dataset_id: int
    collate_fn: Optional[Any] = None


def _normalize_weights(streams: Sequence[DatasetStream]) -> torch.Tensor:
    w = torch.tensor([max(0.0, float(s.weight)) for s in streams], dtype=torch.float32)
    if torch.all(w == 0):
        w = torch.ones_like(w)
    return w / w.sum()


def _standardize_batch(
    batch: Any,
    *,
    dataset_id: int,
    dataset_name: str,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Convert any of the supported batch formats to:
      (x, y, cond, meta)

    Supported underlying formats:
      - (x, y)
      - (x, y, cond)
      - (x, y, cond, meta)
    """
    if not isinstance(batch, (tuple, list)):
        raise TypeError(f"MixLoader expects batch tuple/list, got {type(batch)}")

    if len(batch) == 2:
        x, y = batch
        cond = None
        meta = {}
    elif len(batch) == 3:
        x, y, cond = batch
        meta = {}
    elif len(batch) == 4:
        x, y, cond, meta = batch
        meta = meta or {}
    else:
        raise ValueError(f"Unsupported batch length {len(batch)}; expected 2/3/4")

    if cond is not None and not isinstance(cond, dict):
        raise TypeError(f"cond must be dict or None, got {type(cond)}")

    # Ensure meta has required identifiers
    meta = dict(meta)
    meta.setdefault("dataset_id", int(dataset_id))
    meta.setdefault("dataset_name", str(dataset_name))

    return x, y, cond, meta


class MixLoader:
    """
    Weighted mixture over multiple dataset loaders.
    Iteration yields exactly `steps_per_epoch` batches.

    Example:
      mix = MixLoader(streams, steps_per_epoch=5000, seed=0)
      for x, y, cond, meta in mix:
          ...

    Notes:
      - Each stream loader is iterated cyclically: when exhausted, it is re-initialized.
      - Sampling among streams uses torch.multinomial with a torch.Generator for determinism.
    """

    def __init__(
        self,
        streams: Sequence[DatasetStream],
        *,
        steps_per_epoch: int,
        seed: int = 0,
        log_sampling: bool = False,
    ):
        if len(streams) == 0:
            raise ValueError("MixLoader requires at least one DatasetStream")

        self.streams: List[DatasetStream] = list(streams)
        self.steps_per_epoch = int(steps_per_epoch)
        if self.steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be > 0")

        self.weights = _normalize_weights(self.streams)
        self.gen = torch.Generator()
        self.gen.manual_seed(int(seed))

        self.log_sampling = bool(log_sampling)
        self._sample_counts = torch.zeros(len(self.streams), dtype=torch.long)

        # Create iterators (will be recreated on exhaustion)
        self._iters: List[Iterator] = [iter(s.loader) for s in self.streams]

    def __len__(self) -> int:
        return self.steps_per_epoch

    @property
    def sample_counts(self) -> List[int]:
        """If log_sampling=True, you can inspect how often each stream was sampled in the last epoch."""
        return [int(x) for x in self._sample_counts.tolist()]

    def _next_from_stream(self, i: int) -> Any:
        try:
            return next(self._iters[i])
        except StopIteration:
            self._iters[i] = iter(self.streams[i].loader)
            return next(self._iters[i])

    def __iter__(self):
        # reset epoch counts
        if self.log_sampling:
            self._sample_counts.zero_()

        for _ in range(self.steps_per_epoch):
            # sample stream index
            i = int(torch.multinomial(self.weights, num_samples=1, replacement=True, generator=self.gen).item())
            if self.log_sampling:
                self._sample_counts[i] += 1

            batch = self._next_from_stream(i)
            s = self.streams[i]
            yield _standardize_batch(batch, dataset_id=s.dataset_id, dataset_name=s.name)
