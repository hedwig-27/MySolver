# data/mixture_loader.py
#
# Multi-dataset mixing utilities.
#
# Goal:
#   - Prepare for training on multiple datasets while keeping the training loop uniform.
#   - Each dataset can have its own DataLoader (potentially different batch sizes / lengths).
#   - We mix batches across datasets using a weighted sampling strategy.
#
# Batch protocol (recommended):
#   Each underlying loader yields either:
#     (x, y)                              # legacy
#   or
#     (x, y, cond)                        # preferred
#
# This wrapper converts everything to:
#   (x, y, cond, meta)
# where:
#   cond: dict (may be empty)
#   meta: dict containing dataset_name and dataset_id
#
# Notes:
#   - This file does NOT modify your existing datasets; it's purely a mixing layer.
#   - Start by using this with a single dataset; then add more datasets later.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import random

import torch


BatchLegacy = Tuple[torch.Tensor, torch.Tensor]
BatchWithCond = Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]
BatchMixed = Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], Dict[str, Any]]


@dataclass
class DatasetStream:
    """A single dataset stream to be mixed."""
    name: str
    loader: Any  # torch.utils.data.DataLoader
    weight: float = 1.0
    dataset_id: int = 0


def _normalize_batch(
    batch: Union[BatchLegacy, BatchWithCond],
    dataset_name: str,
    dataset_id: int,
) -> BatchMixed:
    """
    Convert batch to unified format: (x, y, cond, meta)
    """
    if not isinstance(batch, (tuple, list)):
        raise TypeError(f"Expected batch to be tuple/list, got {type(batch)}")

    if len(batch) == 2:
        x, y = batch
        cond: Dict[str, Any] = {}
    elif len(batch) == 3:
        x, y, cond = batch
        if cond is None:
            cond = {}
        if not isinstance(cond, dict):
            raise TypeError(f"Expected cond to be dict, got {type(cond)}")
    else:
        raise ValueError(f"Batch must be (x,y) or (x,y,cond), got len={len(batch)}")

    meta = {"dataset_name": dataset_name, "dataset_id": dataset_id}
    return x, y, cond, meta


class MixLoader:
    """
    Mix multiple DataLoaders into one iterator by weighted random selection.

    Typical usage:
        streams = [
            DatasetStream(name="burgers", loader=burgers_train_loader, weight=1.0, dataset_id=0),
            DatasetStream(name="ks", loader=ks_train_loader, weight=1.0, dataset_id=1),
        ]
        mix = MixtureDataLoader(streams, steps_per_epoch=5000, seed=0)

        for x, y, cond, meta in mix:
            ...

    Important:
      - steps_per_epoch controls how many batches the mixture yields per epoch.
      - Underlying loaders may have different lengths; we cycle them automatically.
    """

    def __init__(
        self,
        streams: Sequence[DatasetStream],
        *,
        steps_per_epoch: Optional[int] = None,
        seed: int = 0,
    ):
        if len(streams) == 0:
            raise ValueError("MixtureDataLoader requires at least one DatasetStream")

        self.streams: List[DatasetStream] = list(streams)
        self.seed = int(seed)

        # Validate weights
        weights = [float(s.weight) for s in self.streams]
        if any(w <= 0 for w in weights):
            raise ValueError(f"All weights must be > 0, got {weights}")
        self.weights = weights

        # Default steps_per_epoch: sum of lengths (best-effort)
        if steps_per_epoch is None:
            total = 0
            for s in self.streams:
                try:
                    total += len(s.loader)
                except TypeError:
                    # Some loaders may not define __len__; fallback to 1000
                    total += 1000
            steps_per_epoch = total
        self.steps_per_epoch = int(steps_per_epoch)

        # Create per-stream iterators (cycled)
        self._iters: List[Iterator] = []

    def __len__(self) -> int:
        return self.steps_per_epoch

    def _reset_iters(self):
        self._iters = [iter(s.loader) for s in self.streams]

    def _next_from_stream(self, idx: int):
        """
        Fetch next batch; if stream iterator is exhausted, re-create it (cycle).
        """
        try:
            return next(self._iters[idx])
        except StopIteration:
            self._iters[idx] = iter(self.streams[idx].loader)
            return next(self._iters[idx])

    def __iter__(self) -> Iterator[BatchMixed]:
        rng = random.Random(self.seed)

        # Reset iterators each epoch; update seed so next epoch differs deterministically
        self._reset_iters()
        # Advance seed so successive epochs get different sampling
        self.seed += 1

        for _ in range(self.steps_per_epoch):
            idx = rng.choices(range(len(self.streams)), weights=self.weights, k=1)[0]
            stream = self.streams[idx]
            batch = self._next_from_stream(idx)
            yield _normalize_batch(batch, stream.name, stream.dataset_id)


def build_streams_from_single(
    name: str,
    train_loader: Any,
    test_loader: Any,
    *,
    weight: float = 1.0,
    dataset_id: int = 0,
) -> Tuple[List[DatasetStream], List[DatasetStream]]:
    """
    Convenience helper to keep your current single-dataset setup working unchanged.
    Returns (train_streams, test_streams).
    """
    train_streams = [DatasetStream(name=name, loader=train_loader, weight=weight, dataset_id=dataset_id)]
    test_streams = [DatasetStream(name=name, loader=test_loader, weight=weight, dataset_id=dataset_id)]
    return train_streams, test_streams
