# train_unisolver_v1.py
# v1：统一 cond schema 的 Unisolver 训练脚本（支持 domain/point/eq_embed 等条件通路）。

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.optim import Adam
from tqdm import tqdm

from models.unisolver1d_v1 import Unisolver1D
from utils.losses import nrmse_loss
from utils.logger import setup_logger
from utils.read_configs import load_config, resolve_loader

from cond import ensure_cond_defaults, move_cond_to_device, validate_cond_dict

from dataloader.mix_loader_v1 import MixLoader, DatasetStream


def save_checkpoint(path, model, optimizer, epoch, best, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best": best,
            "config": config,
        },
        path,
    )


def load_checkpoint(path, model, optimizer, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt.get("model", {}))
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    start_epoch = int(ckpt.get("epoch", 0)) + 1
    best = float(ckpt.get("best", float("inf")))
    return start_epoch, best


def stats_to_tensor(stats: Dict[str, Any], device, dtype, dim: int):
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


def expand_cond_batch(cond: Dict[str, Any], batch_size: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in cond.items():
        if not torch.is_tensor(v):
            out[k] = v
            continue
        if v.ndim == 0:
            out[k] = v.view(1).repeat(batch_size)
        elif v.ndim == 1:
            if k in ("eq_id", "bc_type"):
                out[k] = v.view(1).repeat(batch_size)
            else:
                out[k] = v.view(1, -1).repeat(batch_size, 1)
        elif v.ndim == 2:
            out[k] = v.unsqueeze(0).repeat(batch_size, 1, 1)
        elif v.ndim == 3:
            out[k] = v.unsqueeze(0).repeat(batch_size, 1, 1, 1)
        else:
            out[k] = v
    return out


def rollout_eval_dataset(
    model,
    dataset,
    *,
    steps: int,
    num_trajs: int,
    device: torch.device,
) -> Optional[float]:
    if getattr(model, "decode_mode", "grid") != "grid":
        return None
    if not hasattr(dataset, "get_trajectory"):
        return None

    total = 0.0
    count = 0
    max_trajs = min(num_trajs, getattr(dataset, "N", num_trajs))
    for traj_id in range(max_trajs):
        u = dataset.get_trajectory(traj_id)
        if u.ndim == 3:
            u = u[..., 0]
        T, X = u.shape
        roll_steps = min(steps, T - 1)
        if roll_steps <= 0:
            continue

        cur = torch.from_numpy(u[0]).float().unsqueeze(0).unsqueeze(-1).to(device)
        if getattr(dataset, "include_grid", False):
            grid = torch.from_numpy(dataset.xcoord).float().unsqueeze(0).unsqueeze(-1).to(device)
            cur_in = torch.cat([cur, grid], dim=-1)
        else:
            cur_in = cur

        cond = dataset._build_cond()
        cond = expand_cond_batch(cond, batch_size=1)
        cond = move_cond_to_device(cond, device)

        preds = []
        for _ in range(roll_steps):
            with torch.no_grad():
                pred = model(cur_in, cond=cond)
            preds.append(pred.squeeze(0))
            cur = pred
            if getattr(dataset, "include_grid", False):
                cur_in = torch.cat([cur, grid], dim=-1)
            else:
                cur_in = cur

        pred_seq = torch.stack(preds, dim=0)  # (T', X, 1)
        true_seq = torch.from_numpy(u[1 : roll_steps + 1]).float().unsqueeze(-1).to(device)
        loss = nrmse_loss(pred_seq, true_seq).item()
        total += loss
        count += 1

    if count == 0:
        return None
    return total / count


def _get_datasets_cfg(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    if "datasets" in config:
        if not isinstance(config["datasets"], list) or len(config["datasets"]) == 0:
            raise ValueError("config['datasets'] must be a non-empty list")
        return config["datasets"]
    if "dataset" in config:
        return [config["dataset"]]
    raise ValueError("Config must have either 'dataset' or 'datasets'")


def build_streams_and_stats(
    datasets_cfg: List[Dict[str, Any]],
    training_cfg: Dict[str, Any],
    logger,
    registry_path: str,
    eq_embed_path: Optional[str],
) -> Tuple[List[DatasetStream], List[DatasetStream], Dict[int, Dict[str, Any]], int, int]:
    train_streams: List[DatasetStream] = []
    test_streams: List[DatasetStream] = []
    stats_map: Dict[int, Dict[str, Any]] = {}

    dim_ref: Optional[int] = None
    C_ref: Optional[int] = None

    for dataset_id, dcfg in enumerate(datasets_cfg):
        loader_fn = resolve_loader(dcfg["loader"])

        # Pass through conditioning overrides if the loader supports them.
        passthrough = {
            k: v
            for k, v in dcfg.items()
            if k
            in (
                "eq_id",
                "bc_type",
                "nu",
                "beta",
                "domain",
                "point_source",
                "point_dim",
                "task",
                "num_query",
                "coord_norm",
                "coord_order",
                "t_range",
            )
        }
        name = dcfg.get("name", f"ds{dataset_id}")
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
            dataset_name=name,
            cond_registry_path=registry_path,
            eq_embed_path=eq_embed_path,
            **passthrough,
        )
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


def parse_batch(
    batch: Any,
    *,
    device: torch.device,
    default_meta: Dict[str, Any],
    point_dim: int,
    decode_mode: str = "grid",
    # cond defaults (for legacy datasets)
    default_eq_id: int = 0,
    default_bc_type: int = 0,
    default_domain: float = 0.001,
    validate_cond: bool = False,
    strict_cond: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], Dict[str, Any]]:
    """
    Normalize to (x, y, cond, meta) and ensure cond has required keys.
    """
    if not isinstance(batch, (tuple, list)):
        raise TypeError(f"Batch must be tuple/list, got {type(batch)}")

    if len(batch) == 2:
        x, y = batch
        cond = None
        meta = dict(default_meta)
    elif len(batch) == 3:
        x, y, cond = batch
        meta = dict(default_meta)
    elif len(batch) == 4:
        x, y, cond, meta = batch
        meta = meta or {}
        if "dataset_id" not in meta:
            meta["dataset_id"] = default_meta.get("dataset_id", 0)
        if "dataset_name" not in meta:
            meta["dataset_name"] = default_meta.get("dataset_name", "dataset")
    else:
        raise ValueError(f"Unsupported batch length: {len(batch)}")

    x = x.to(device)
    y = y.to(device)

    if cond is None:
        if strict_cond:
            raise ValueError("cond is missing; use Unisolver loaders with full conditions.")
        cond = ensure_cond_defaults(
            cond,
            batch_size=x.shape[0],
            device=device,
            default_eq_id=default_eq_id,
            default_bc_type=default_bc_type,
            default_domain=default_domain,
        )

    if not isinstance(cond, dict):
        raise TypeError(f"cond must be dict, got {type(cond)}")

    for k in ("eq_id", "bc_type", "domain"):
        if k not in cond:
            raise KeyError(f"cond missing required key '{k}'")

    if point_dim > 0 and (cond.get("point") is None):
        if strict_cond:
            raise ValueError("cond['point'] is required when point_dim > 0")
        cond["point"] = None

    if "point_mask" not in cond and point_dim > 0:
        if cond.get("point") is not None:
            B, X, _ = x.shape
            cond["point_mask"] = torch.ones((B, X), device=device, dtype=torch.bool)
        else:
            cond["point_mask"] = None

    if "domain_mask" not in cond:
        cond["domain_mask"] = torch.ones_like(cond["domain"])

    if "eq_embed" not in cond:
        cond["eq_embed"] = None

    if decode_mode == "inr":
        if "query_coords" not in cond or cond["query_coords"] is None:
            if strict_cond:
                raise ValueError("cond['query_coords'] is required for decode_mode='inr'")
            cond["query_coords"] = None

    cond = move_cond_to_device(cond, device)

    if validate_cond:
        validate_cond_dict(cond, batch_size=x.shape[0], schema=None, allow_missing_optional=True)

    return x, y, cond, meta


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
    point_dim: int,
    decode_mode: str,
    default_eq_id: int,
    default_bc_type: int,
    default_domain: float,
    validate_cond: bool,
    strict_cond: bool,
):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total = 0.0
    it = tqdm(loader, desc=f"{'Train' if is_train else 'Test'} {epoch:03d}", leave=False)

    for batch in it:
        x, y, cond, meta = parse_batch(
            batch,
            device=device,
            default_meta=default_meta,
            point_dim=point_dim,
            decode_mode=decode_mode,
            default_eq_id=default_eq_id,
            default_bc_type=default_bc_type,
            default_domain=default_domain,
            validate_cond=validate_cond,
            strict_cond=strict_cond,
        )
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
    base_dir = Path(logging_cfg.get("output_dir", "results"))
    run_dir = base_dir / f"{logging_cfg['log_prefix']}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / f"{logging_cfg['log_prefix']}_{ts}.log"
    logger = setup_logger(log_path, logging_cfg.get("logger_name", "train-unisolver-v1"))
    logger.info(json.dumps(config, indent=2))

    datasets_cfg = _get_datasets_cfg(config)
    registry_path = config.get("conditioning", {}).get("registry_path", "cond/pde_conditions.yaml")
    eq_embed_path = config.get("conditioning", {}).get("eq_embed_path")
    logger.info(f"[CondRegistry] path={registry_path}")
    logger.info(f"[CondRegistry] eq_embed_path={eq_embed_path}")
    train_streams, test_streams, stats_map, dim, C = build_streams_and_stats(
        datasets_cfg, training_cfg, logger, registry_path, eq_embed_path
    )

    include_grid = bool(datasets_cfg[0].get("include_grid", True))
    in_channels = C + (dim if include_grid else 0)
    out_channels = C
    logger.info(f"[Channels] dim={dim}, C={C}, include_grid={include_grid}, in={in_channels}, out={out_channels}")

    # Model conditioning dims
    domain_dim = int(model_cfg.get("domain_dim", 1))        # Burgers -> 1 (nu)
    point_dim = int(model_cfg.get("point_dim", 0))
    eq_embed_dim = int(model_cfg.get("eq_embed_dim", 0))    # simulated LLM -> 0 by default
    dom_frac = float(model_cfg.get("dom_frac", 0.5))
    decouple_cond = bool(model_cfg.get("decouple_cond", True))
    use_domain_mask = bool(model_cfg.get("use_domain_mask", False))
    use_ref_pos = bool(model_cfg.get("use_ref_pos", False))
    ref_points = int(model_cfg.get("ref_points", 8))
    decode_mode = str(model_cfg.get("decode_mode", "grid"))
    inr_depth = int(model_cfg.get("inr_depth", 8))
    inr_dim = model_cfg.get("inr_dim", None)
    inr_coord_dim = int(model_cfg.get("inr_coord_dim", 2))
    inr_code_mode = str(model_cfg.get("inr_code_mode", "weighted"))
    validate_cond = bool(training_cfg.get("validate_cond", False))
    strict_cond = bool(training_cfg.get("strict_cond", True))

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
        domain_dim=domain_dim,
        point_dim=point_dim,
        eq_embed_dim=eq_embed_dim,
        dom_frac=dom_frac,
        decouple_cond=decouple_cond,
        use_domain_mask=use_domain_mask,
        use_ref_pos=use_ref_pos,
        ref_points=ref_points,
        decode_mode=decode_mode,
        inr_depth=inr_depth,
        inr_dim=inr_dim,
        inr_coord_dim=inr_coord_dim,
        inr_code_mode=inr_code_mode,
        validate_cond=False,  # we validate in the trainer; keep model fast
    ).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=float(training_cfg["lr"]),
        weight_decay=float(training_cfg.get("weight_decay", 0.0)),
    )

    # checkpoint settings
    ckpt_dir = run_dir
    ckpt_prefix = training_cfg.get("ckpt_prefix", logging_cfg.get("log_prefix", "unisolver"))
    save_best = bool(training_cfg.get("save_best", True))
    save_last = bool(training_cfg.get("save_last", True))
    save_every = int(training_cfg.get("save_every", 0))
    resume_path = training_cfg.get("resume_path")
    best = float("inf")
    start_epoch = 1
    if resume_path:
        resume_path = Path(resume_path)
        if resume_path.exists():
            start_epoch, best = load_checkpoint(resume_path, model, optimizer, device)
            logger.info(f"[Resume] loaded {resume_path} start_epoch={start_epoch} best={best:.6f}")
        else:
            logger.warning(f"[Resume] resume_path not found: {resume_path}")

    # Defaults used only if a legacy dataset forgets to provide cond keys.
    # Prefer to set these per dataset in config, but this is a reasonable global fallback.
    default_eq_id = int(datasets_cfg[0].get("eq_id", 0))
    default_bc_type = int(datasets_cfg[0].get("bc_type", 0))
    default_domain = datasets_cfg[0].get("domain")
    if default_domain is None:
        default_domain = [0.0 for _ in range(domain_dim)]

    # Choose loader(s)
    if len(train_streams) == 1:
        train_loader = train_streams[0].loader
        test_loader = test_streams[0].loader
        default_meta = {"dataset_id": 0, "dataset_name": train_streams[0].name}
        logger.info("[Mix] Single dataset mode (no mixing).")
        eval_all = False
    else:
        steps_per_epoch = int(training_cfg.get("steps_per_epoch", sum(len(s.loader) for s in train_streams)))
        train_loader = MixLoader(train_streams, steps_per_epoch=steps_per_epoch, seed=seed)
        eval_all = bool(training_cfg.get("eval_all_datasets", False))
        default_meta = {"dataset_id": 0, "dataset_name": train_streams[0].name}
        if eval_all:
            test_loader = None
            logger.info("[Mix] Multi-dataset mode (mix train). Will eval ALL datasets separately.")
        else:
            test_loader = test_streams[0].loader
            logger.info("[Mix] Multi-dataset mode (mix train). Will eval ONLY dataset[0].")

    # Sanity batch
    first_batch = next(iter(train_loader))
    x0, y0, c0, m0 = parse_batch(
        first_batch,
        device=device,
        default_meta=default_meta,
        point_dim=point_dim,
        decode_mode=decode_mode,
        default_eq_id=default_eq_id,
        default_bc_type=default_bc_type,
        default_domain=default_domain,
        validate_cond=validate_cond,
        strict_cond=strict_cond,
    )
    logger.info(f"[Sanity] x={tuple(x0.shape)} y={tuple(y0.shape)} cond_keys={list(c0.keys())} meta={m0}")
    logger.info(f"[Sanity] cond.eq_id[0]={int(c0['eq_id'][0])} bc_type[0]={int(c0['bc_type'][0])} domain_shape={tuple(c0['domain'].shape)}")

    epochs = int(training_cfg["epochs"])
    rollout_eval = bool(training_cfg.get("rollout_eval", False))
    rollout_every = int(training_cfg.get("rollout_every", 0))
    rollout_steps = int(training_cfg.get("rollout_steps", 20))
    rollout_trajs = int(training_cfg.get("rollout_trajs", 4))
    for ep in range(start_epoch, epochs + 1):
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
            point_dim=point_dim,
            decode_mode=decode_mode,
            default_eq_id=default_eq_id,
            default_bc_type=default_bc_type,
            default_domain=default_domain,
            validate_cond=validate_cond,
            strict_cond=strict_cond,
        )

        test_metric = None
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
                point_dim=point_dim,
                decode_mode=decode_mode,
                default_eq_id=default_eq_id,
                default_bc_type=default_bc_type,
                default_domain=default_domain,
                validate_cond=validate_cond,
                strict_cond=strict_cond,
            )
            logger.info(
                f"[Epoch {ep:03d}] train nRMSE={train_loss:.6f} | test nRMSE={test_loss:.6f} | time={time.time()-t0:.1f}s"
            )
            test_metric = test_loss
            if rollout_eval and rollout_every > 0 and ep % rollout_every == 0:
                r = rollout_eval_dataset(
                    model,
                    test_loader.dataset,
                    steps=rollout_steps,
                    num_trajs=rollout_trajs,
                    device=device,
                )
                if r is not None:
                    logger.info(f"[Epoch {ep:03d}] rollout nRMSE={r:.6f} steps={rollout_steps}")
        else:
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
                    point_dim=point_dim,
                    decode_mode=decode_mode,
                    default_eq_id=default_eq_id,
                    default_bc_type=default_bc_type,
                    default_domain=default_domain,
                    validate_cond=validate_cond,
                    strict_cond=strict_cond,
                )
                logger.info(
                    f"[Epoch {ep:03d}] train nRMSE={train_loss:.6f} | test(ds0) nRMSE={test_loss:.6f} | time={time.time()-t0:.1f}s"
                )
                test_metric = test_loss
                if rollout_eval and rollout_every > 0 and ep % rollout_every == 0:
                    r = rollout_eval_dataset(
                        model,
                        test_loader.dataset,
                        steps=rollout_steps,
                        num_trajs=rollout_trajs,
                        device=device,
                    )
                    if r is not None:
                        logger.info(f"[Epoch {ep:03d}] rollout(ds0) nRMSE={r:.6f} steps={rollout_steps}")
            else:
                losses = []
                for s in test_streams:
                    meta = {"dataset_id": s.dataset_id, "dataset_name": s.name}
                    l = run_epoch(
                        model,
                        s.loader,
                        optimizer=None,
                        device=device,
                        epoch=ep,
                        stats_map=stats_map,
                        dim=dim,
                        default_meta=meta,
                        point_dim=point_dim,
                        decode_mode=decode_mode,
                        default_eq_id=default_eq_id,
                        default_bc_type=default_bc_type,
                        default_domain=default_domain,
                        validate_cond=validate_cond,
                        strict_cond=strict_cond,
                    )
                    losses.append((s.name, l))
                msg = " | ".join([f"{n}:{v:.6f}" for n, v in losses])
                logger.info(
                    f"[Epoch {ep:03d}] train nRMSE={train_loss:.6f} | test {msg} | time={time.time()-t0:.1f}s"
                )
                if losses:
                    test_metric = sum(v for _, v in losses) / len(losses)
                if rollout_eval and rollout_every > 0 and ep % rollout_every == 0:
                    r_list = []
                    for s in test_streams:
                        r = rollout_eval_dataset(
                            model,
                            s.loader.dataset,
                            steps=rollout_steps,
                            num_trajs=rollout_trajs,
                            device=device,
                        )
                        if r is not None:
                            r_list.append((s.name, r))
                    if r_list:
                        rmsg = " | ".join([f"{n}:{v:.6f}" for n, v in r_list])
                        logger.info(f"[Epoch {ep:03d}] rollout {rmsg} steps={rollout_steps}")

        if test_metric is not None:
            if save_best and test_metric < best:
                best = test_metric
                save_checkpoint(ckpt_dir / f"{ckpt_prefix}_best.pt", model, optimizer, ep, best, config)
            if save_last:
                save_checkpoint(ckpt_dir / f"{ckpt_prefix}_last.pt", model, optimizer, ep, best, config)
            if save_every > 0 and ep % save_every == 0:
                save_checkpoint(ckpt_dir / f"{ckpt_prefix}_epoch{ep:03d}.pt", model, optimizer, ep, best, config)


if __name__ == "__main__":
    main()
