# train_mix.py
#
# Multi-dataset-ready trainer for Unisolver1D (next-step).
#
# Supports:
#   - Single dataset config:  config["dataset"]  (legacy)
#   - Multi-dataset config:   config["datasets"] (preferred)
#
# Each dataset loader should return:
#   train_loader, test_loader, stats
# where train_loader yields either:
#   (x, y) or (x, y, cond)
# and cond is a dict with meaningful PDE conditioning (recommended).
#
# If you use MixLoader (from mix_loader.py), it should yield:
#   (x, y, cond, meta)
# where meta contains dataset_id/dataset_name.
#
# Critical for multi-dataset correctness:
#   - stats are tracked per dataset_id: stats_map[dataset_id] = {"mean":..., "std":...}
#   - denormalization uses the per-batch dataset_id from meta.
#
# NOTE:
#   This file assumes your existing utils:
#     - utils.read_configs.load_config / resolve_loader
#     - utils.losses.nrmse_loss
#     - utils.logger.setup_logger

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch.optim import Adam
from tqdm import tqdm

from models.unisolver1d import Unisolver1D
from utils.losses import nrmse_loss
from utils.logger import setup_logger
from utils.read_configs import load_config, resolve_loader

# Your renamed mixer:
from data.mix_loader import MixLoader, DatasetStream  # DatasetStream must exist in your mix_loader.py


def stats_to_tensor(stats: Dict[str, Any], device, dtype, dim: int):
    """
    Convert stats to broadcastable torch tensors.

    dim=1 -> (1, 1, C)
    dim=2 -> (1, 1, 1, C)
    """
    m = torch.as_tensor(stats["mean"], device=device, dtype=dtype)
    s = torch.as_tensor(stats["std"], device=device, dtype=dtype)

    if m.ndim == 0:  # scalar
        if dim == 1:
            m = m.view(1, 1, 1)
            s = s.view(1, 1, 1)
        else:
            m = m.view(1, 1, 1, 1)
            s = s.view(1, 1, 1, 1)
    else:  # (C,)
        if dim == 1:
            m = m.view(1, 1, -1)
            s = s.view(1, 1, -1)
        else:
            m = m.view(1, 1, 1, -1)
            s = s.view(1, 1, 1, -1)

    return m, s


def infer_C_from_stats(stats) -> int:
    mean = stats.get("mean", 0.0)
    if isinstance(mean, (list, tuple)):
        return len(mean)
    if hasattr(mean, "shape") and getattr(mean, "ndim", 0) > 0:
        return int(len(mean))
    return 1


def _move_cond_to_device(cond: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in cond.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def parse_batch(
    batch: Any,
    *,
    device: torch.device,
    default_meta: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], Dict[str, Any]]:
    """
    Normalize batch formats to (x, y, cond, meta)

    Supported:
      (x, y)
      (x, y, cond)
      (x, y, cond, meta)  # from MixLoader
    """
    if not isinstance(batch, (tuple, list)):
        raise TypeError(f"Batch must be tuple/list, got {type(batch)}")

    if len(batch) == 2:
        x, y = batch
        cond = {}
        meta = dict(default_meta)
    elif len(batch) == 3:
        x, y, cond = batch
        cond = cond or {}
        if not isinstance(cond, dict):
            raise TypeError(f"cond must be dict, got {type(cond)}")
        meta = dict(default_meta)
    elif len(batch) == 4:
        x, y, cond, meta = batch
        cond = cond or {}
        if not isinstance(cond, dict):
            raise TypeError(f"cond must be dict, got {type(cond)}")
        meta = meta or {}
        # ensure required keys
        if "dataset_id" not in meta:
            meta["dataset_id"] = default_meta.get("dataset_id", 0)
        if "dataset_name" not in meta:
            meta["dataset_name"] = default_meta.get("dataset_name", "dataset")
    else:
        raise ValueError(f"Unsupported batch length: {len(batch)}")

    x = x.to(device)
    y = y.to(device)
    cond = _move_cond_to_device(cond, device)

    return x, y, cond, meta


def build_streams_and_stats(
    datasets_cfg: List[Dict[str, Any]],
    training_cfg: Dict[str, Any],
    logger,
) -> Tuple[List[DatasetStream], List[DatasetStream], Dict[int, Dict[str, Any]], int, int]:
    """
    Build per-dataset loaders and stats_map.

    Returns:
      train_streams, test_streams, stats_map, dim, C
    where dim/C are checked for compatibility across datasets (for single-model training).
    """
    train_streams: List[DatasetStream] = []
    test_streams: List[DatasetStream] = []
    stats_map: Dict[int, Dict[str, Any]] = {}

    # Compatibility checks:
    dim_ref: Optional[int] = None
    C_ref: Optional[int] = None

    for dataset_id, dcfg in enumerate(datasets_cfg):
        loader_fn = resolve_loader(dcfg["loader"])

        train_loader, test_loader, stats = loader_fn(
            dcfg["path"],
            batch_size=training_cfg["batch_size"],
            seed=training_cfg["seed"],
            n_res=dcfg["n_res"],
            timesteps=dcfg["timesteps"],
            n_train_traj=dcfg["n_train_traj"],
            n_test_traj=dcfg["n_test_traj"],
            include_grid=dcfg.get("include_grid", True),
            normalize=dcfg.get("normalize", True),
            num_workers=training_cfg.get("num_workers", 0),
            # extra kwargs are allowed by some loaders (e.g., our burgers1d_unisolver)
            **{k: v for k, v in dcfg.items() if k in ("eq_id", "bc_type", "nu")},
        )

        name = dcfg.get("name", f"ds{dataset_id}")
        weight = float(dcfg.get("weight", 1.0))

        train_streams.append(DatasetStream(name=name, loader=train_loader, weight=weight, dataset_id=dataset_id))
        test_streams.append(DatasetStream(name=name, loader=test_loader, weight=weight, dataset_id=dataset_id))
        stats_map[dataset_id] = stats

        dim_i = int(dcfg.get("dim", 1))
        C_i = infer_C_from_stats(stats)

        logger.info(f"[Dataset {dataset_id}] name={name} dim={dim_i} C={C_i} weight={weight}")
        logger.info(f"[Dataset {dataset_id}] train_batches={len(train_loader)} test_batches={len(test_loader)}")
        logger.info(f"[Dataset {dataset_id}] stats mean={stats['mean']} std={stats['std']}")

        if dim_ref is None:
            dim_ref = dim_i
        elif dim_ref != dim_i:
            raise ValueError(f"All datasets must share same dim for a single model. Got {dim_ref} vs {dim_i}")

        if C_ref is None:
            C_ref = C_i
        elif C_ref != C_i:
            raise ValueError(f"All datasets must share same physical channels C for a single model. Got {C_ref} vs {C_i}")

    assert dim_ref is not None and C_ref is not None
    return train_streams, test_streams, stats_map, dim_ref, C_ref


def denorm_if_needed(
    pred: torch.Tensor,
    y: torch.Tensor,
    *,
    stats_map: Dict[int, Dict[str, Any]],
    dataset_id: int,
    dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    stats = stats_map.get(dataset_id, None)
    if stats is None:
        return pred, y
    m, s = stats_to_tensor(stats, pred.device, pred.dtype, dim)
    return pred * s + m, y * s + m


def run_epoch(
    model,
    loader,
    *,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    epoch: int,
    stats_map: Dict[int, Dict[str, Any]],
    dim: int,
    default_meta: Dict[str, Any],
):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total = 0.0
    it = tqdm(loader, desc=f"{'Train' if is_train else 'Test'} {epoch:03d}", leave=False)

    for batch in it:
        x, y, cond, meta = parse_batch(batch, device=device, default_meta=default_meta)
        dataset_id = int(meta.get("dataset_id", 0))

        if is_train:
            pred = model(x, cond=cond)
            pred_den, y_den = denorm_if_needed(pred, y, stats_map=stats_map, dataset_id=dataset_id, dim=dim)
            loss = nrmse_loss(pred_den, y_den)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                pred = model(x, cond=cond)
                pred_den, y_den = denorm_if_needed(pred, y, stats_map=stats_map, dataset_id=dataset_id, dim=dim)
                loss = nrmse_loss(pred_den, y_den)

        total += loss.item()
        it.set_postfix(nRMSE=f"{loss.item():.6f}", ds=str(meta.get("dataset_name", "")))

    return total / max(len(loader), 1)


def _get_datasets_cfg(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Accept both legacy single-dataset config and new multi-dataset config.
    """
    if "datasets" in config:
        if not isinstance(config["datasets"], list) or len(config["datasets"]) == 0:
            raise ValueError("config['datasets'] must be a non-empty list")
        return config["datasets"]

    if "dataset" in config:
        # legacy: wrap single dataset into list
        return [config["dataset"]]

    raise ValueError("Config must have either 'dataset' or 'datasets'")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    training_cfg = config["training"]
    model_cfg = config["model"]
    logging_cfg = config["logging"]

    seed = int(training_cfg.get("seed", 0))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # logger
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(logging_cfg.get("output_dir", "results"))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{logging_cfg['log_prefix']}_{ts}.log"
    logger = setup_logger(log_path, logging_cfg.get("logger_name", "train-mix"))
    logger.info(json.dumps(config, indent=2))

    # datasets & stats
    datasets_cfg = _get_datasets_cfg(config)
    train_streams, test_streams, stats_map, dim, C = build_streams_and_stats(datasets_cfg, training_cfg, logger)

    # Compute channels (must be compatible across datasets for this trainer)
    include_grid = bool(datasets_cfg[0].get("include_grid", True))
    in_channels = C + (dim if include_grid else 0)
    out_channels = C
    logger.info(f"[Channels] dim={dim}, C={C}, include_grid={include_grid}, in={in_channels}, out={out_channels}")

    # Model
    model = Unisolver1D(
        in_channels=in_channels,
        out_channels=out_channels,
        patch_size=model_cfg.get("patch_size", 16),
        dim=model_cfg.get("dim", 128),
        depth=model_cfg.get("depth", 4),
        heads=model_cfg.get("heads", 8),
        mlp_ratio=float(model_cfg.get("mlp_ratio", 4.0)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        cond_dim=model_cfg.get("cond_dim", 128),
        eq_vocab=model_cfg.get("eq_vocab", 16),
        bc_vocab=model_cfg.get("bc_vocab", 16),
        use_nu=bool(model_cfg.get("use_nu", True)),
    ).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=float(training_cfg["lr"]),
        weight_decay=float(training_cfg.get("weight_decay", 0.0)),
    )

    # Single dataset: you can just use the raw train_loader/test_loader (fast path)
    # Multi dataset: use MixLoader to mix streams.
    if len(train_streams) == 1:
        train_loader = train_streams[0].loader
        test_loader = test_streams[0].loader
        default_meta = {"dataset_id": 0, "dataset_name": train_streams[0].name}
        logger.info("[Mix] Single dataset mode (no mixing).")
    else:
        steps_per_epoch = int(training_cfg.get("steps_per_epoch", sum(len(s.loader) for s in train_streams)))
        train_loader = MixLoader(train_streams, steps_per_epoch=steps_per_epoch, seed=seed)
        # For test, you usually DON'T mix; evaluate each dataset separately.
        # Here, we keep it simple: test on the first dataset unless you set eval_all=True.
        eval_all = bool(training_cfg.get("eval_all_datasets", False))
        default_meta = {"dataset_id": 0, "dataset_name": train_streams[0].name}

        if eval_all:
            # we'll evaluate per dataset in a loop below
            test_loader = None
            logger.info("[Mix] Multi-dataset mode (mix train). Will eval ALL datasets separately.")
        else:
            test_loader = test_streams[0].loader
            logger.info("[Mix] Multi-dataset mode (mix train). Will eval ONLY dataset[0].")

    # Sanity check one batch
    first_batch = next(iter(train_loader))
    x0, y0, cond0, meta0 = parse_batch(first_batch, device=device, default_meta=default_meta)
    logger.info(f"[Sanity] x={tuple(x0.shape)} y={tuple(y0.shape)} cond_keys={list(cond0.keys())} meta={meta0}")

    epochs = int(training_cfg["epochs"])
    for ep in range(1, epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            device=device,
            epoch=ep,
            stats_map=stats_map,
            dim=dim,
            default_meta=default_meta,
        )

        if len(train_streams) == 1:
            test_loss = run_epoch(
                model,
                test_loader,
                optimizer=None,
                device=device,
                epoch=ep,
                stats_map=stats_map,
                dim=dim,
                default_meta=default_meta,
            )
            logger.info(
                f"[Epoch {ep:03d}] train nRMSE={train_loss:.6f} | test nRMSE={test_loss:.6f} | time={time.time()-t0:.1f}s"
            )
        else:
            eval_all = bool(training_cfg.get("eval_all_datasets", False))
            if not eval_all:
                test_loss = run_epoch(
                    model,
                    test_loader,
                    optimizer=None,
                    device=device,
                    epoch=ep,
                    stats_map=stats_map,
                    dim=dim,
                    default_meta=default_meta,
                )
                logger.info(
                    f"[Epoch {ep:03d}] train nRMSE={train_loss:.6f} | test(ds0) nRMSE={test_loss:.6f} | time={time.time()-t0:.1f}s"
                )
            else:
                # Evaluate each dataset separately
                losses = []
                for s in test_streams:
                    dl = s.loader
                    meta = {"dataset_id": s.dataset_id, "dataset_name": s.name}
                    l = run_epoch(
                        model,
                        dl,
                        optimizer=None,
                        device=device,
                        epoch=ep,
                        stats_map=stats_map,
                        dim=dim,
                        default_meta=meta,
                    )
                    losses.append((s.name, l))
                msg = " | ".join([f"{n}:{v:.6f}" for n, v in losses])
                logger.info(
                    f"[Epoch {ep:03d}] train nRMSE={train_loss:.6f} | test {msg} | time={time.time()-t0:.1f}s"
                )


if __name__ == "__main__":
    main()
