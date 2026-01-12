# train_unisolver.py
#
# Train Unisolver-style next-step predictor on the SAME pipeline as your FNO baseline:
# - Same dataset loader (from config["dataset"]["loader"])
# - Same normalization stats handling (denormalize before computing nRMSE)
# - Same nRMSE loss/metric
#
# Model: Unisolver1D (file: models/unisolver1d.py)
# Forward signature: pred = model(x, cond=cond_dict)
#   x:    (B, X, C_in)  (e.g., u_t + grid)
#   pred: (B, X, C_out) (e.g., u_{t+1})
#
# Cond dict (for Burgers):
#   eq_id:   0 (Burgers)
#   bc_type: 0 (periodic)
#   nu:      dataset_cfg.get("nu", 0.001)

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.optim import Adam
from tqdm import tqdm

from models.unisolver1d import Unisolver1D
from utils.losses import nrmse_loss
from utils.logger import setup_logger
from utils.read_configs import load_config, resolve_loader


def stats_to_tensor(stats, device, dtype, dim):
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


def build_static_cond(batch_size, device, dataset_cfg):
    """
    Build per-batch condition dict for Unisolver1D.
    For Burgers comparison, we keep conditions constant:
      - eq_id = 0
      - bc_type = 0 (periodic)
      - nu from config or default 0.001
    """
    nu_val = float(dataset_cfg.get("nu", 0.001))
    cond = {
        "eq_id": torch.zeros(batch_size, device=device, dtype=torch.long),
        "bc_type": torch.zeros(batch_size, device=device, dtype=torch.long),
        "nu": torch.full((batch_size,), nu_val, device=device, dtype=torch.float32),
    }
    return cond


def run_epoch(model, loader, dim, optimizer=None, device="cpu", epoch=0, stats=None, dataset_cfg=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total = 0.0
    it = tqdm(loader, desc=f"Epoch {epoch:03d}", leave=False)

    for x, y in it:
        x, y = x.to(device), y.to(device)

        # Build conditions for this batch
        cond = build_static_cond(x.shape[0], device, dataset_cfg or {})

        if is_train:
            pred = model(x, cond=cond)
            if stats is not None:
                m, s = stats_to_tensor(stats, pred.device, pred.dtype, dim)
                pred = pred * s + m
                y = y * s + m
            loss = nrmse_loss(pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                pred = model(x, cond=cond)
                if stats is not None:
                    m, s = stats_to_tensor(stats, pred.device, pred.dtype, dim)
                    pred = pred * s + m
                    y = y * s + m
                loss = nrmse_loss(pred, y)

        total += loss.item()
        it.set_postfix(nRMSE=f"{loss.item():.6f}")

    return total / max(len(loader), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    dataset_cfg = config["dataset"]
    model_cfg = config["model"]
    training_cfg = config["training"]
    logging_cfg = config["logging"]

    dim = int(dataset_cfg.get("dim", 1))

    seed = int(training_cfg.get("seed", 0))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # logger
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(logging_cfg.get("output_dir", "results"))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{logging_cfg['log_prefix']}_{ts}.log"
    logger = setup_logger(log_path, logging_cfg.get("logger_name", "train-unisolver"))
    logger.info(json.dumps(config, indent=2))

    # data (reuse the exact same loader as FNO baseline)
    loader_fn = resolve_loader(dataset_cfg["loader"])
    train_loader, test_loader, stats = loader_fn(
        dataset_cfg["path"],
        batch_size=training_cfg["batch_size"],
        seed=training_cfg["seed"],
        n_res=dataset_cfg["n_res"],
        timesteps=dataset_cfg["timesteps"],
        n_train_traj=dataset_cfg["n_train_traj"],
        n_test_traj=dataset_cfg["n_test_traj"],
        include_grid=dataset_cfg["include_grid"],
        normalize=dataset_cfg["normalize"],
        num_workers=training_cfg.get("num_workers", 0),
    )

    logger.info(f"Train batches={len(train_loader)}, Test batches={len(test_loader)}")
    logger.info(f"Stats mean={stats['mean']}, std={stats['std']}")

    # infer number of physical channels C
    if isinstance(stats["mean"], (list, tuple)):
        C = len(stats["mean"])
    elif hasattr(stats["mean"], "shape") and len(getattr(stats["mean"], "shape", [])) > 0:
        C = int(len(stats["mean"]))
    else:
        C = 1

    logger.info(f"[Dataset] inferred physical channels C = {C}")

    # channels must match the baseline logic
    in_channels = C + (dim if dataset_cfg["include_grid"] else 0)
    out_channels = C

    # build Unisolver1D config dict (kept flexible; safe defaults if missing)
    unisolver_kwargs = dict(
        in_channels=in_channels,
        out_channels=out_channels,
    )

    # pass through common hyperparams if present
    # (your Unisolver1D implementation can choose to accept/ignore these)
    for k in [
        "patch_size",
        "dim",
        "depth",
        "heads",
        "mlp_ratio",
        "dropout",
        "cond_dim",
        "eq_vocab",
        "bc_vocab",
        "use_nu",
    ]:
        if k in model_cfg:
            unisolver_kwargs[k] = model_cfg[k]

    model = Unisolver1D(**unisolver_kwargs).to(device)

    logger.info(
        f"[Model] Unisolver1D in_channels={in_channels}, out_channels={out_channels}, dim={dim}, device={device}"
    )

    optimizer = Adam(
        model.parameters(),
        lr=training_cfg["lr"],
        weight_decay=training_cfg.get("weight_decay", 0.0),
    )

    # sanity check: one batch shape
    x0, y0 = next(iter(train_loader))
    logger.info(f"[Sanity] batch x shape = {tuple(x0.shape)}, y shape = {tuple(y0.shape)}")

    # training loop
    for ep in range(1, training_cfg["epochs"] + 1):
        t0 = time.time()
        train_loss = run_epoch(
            model, train_loader, dim, optimizer, device, ep, stats, dataset_cfg
        )
        test_loss = run_epoch(
            model, test_loader, dim, None, device, ep, stats, dataset_cfg
        )
        logger.info(
            f"[Epoch {ep:03d}] "
            f"train nRMSE={train_loss:.6f}, "
            f"test nRMSE={test_loss:.6f}, "
            f"time={time.time()-t0:.1f}s"
        )


if __name__ == "__main__":
    main()
