import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.optim import Adam
from tqdm import tqdm

from models.fno1d import FNO1d
from models.fno2d import FNO2d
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


def run_epoch(model, loader, dim, optimizer=None, device="cpu", epoch=0, stats=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total = 0.0
    it = tqdm(loader, desc=f"Epoch {epoch:03d}", leave=False)

    for x, y in it:
        x, y = x.to(device), y.to(device)

        if is_train:
            pred = model(x)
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
                pred = model(x)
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

    dim = dataset_cfg.get("dim", 1)

    seed = training_cfg.get("seed", 0)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # logger
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path(logging_cfg.get("output_dir", "results"))
    run_dir = base_dir / f"{logging_cfg['log_prefix']}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / f"{logging_cfg['log_prefix']}_{ts}.log"
    logger = setup_logger(log_path, logging_cfg.get("logger_name", "train-fno"))

    logger.info(json.dumps(config, indent=2))

    # data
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
    logger.info(f"[Dataset] stats mean shape = {getattr(stats['mean'], 'shape', 'scalar')}")
    logger.info(f"[Dataset] stats std  shape = {getattr(stats['std'], 'shape', 'scalar')}")

    # model selection
    # in_channels = 1 + (dim if dataset_cfg["include_grid"] else 0)
    in_channels = C + (dim if dataset_cfg["include_grid"] else 0)
    out_channels = C


    if dim == 1:
        model = FNO1d(
        modes=model_cfg["modes"],
        width=model_cfg["width"],
        in_channels=in_channels,
        out_channels=out_channels,
        n_layers=model_cfg["n_layers"],
    )
    else:
        model = FNO2d(
        modes1=model_cfg["modes1"],
        modes2=model_cfg["modes2"],
        width=model_cfg["width"],
        in_channels=in_channels,
        out_channels=out_channels,
        n_layers=model_cfg["n_layers"],
    )

    model = model.to(device)
    logger.info(
        f"[Model] in_channels = {in_channels}, out_channels = {out_channels}, dim = {dim}"
    )


    optimizer = Adam(
        model.parameters(),
        lr=training_cfg["lr"],
        weight_decay=training_cfg.get("weight_decay", 0.0),
    )

    # checkpoint settings
    ckpt_dir = run_dir
    ckpt_prefix = training_cfg.get("ckpt_prefix", logging_cfg.get("log_prefix", "fno"))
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
    
    # sanity check: one batch shape
    x0, y0 = next(iter(train_loader))
    logger.info(
        f"[Sanity] batch x shape = {tuple(x0.shape)}, y shape = {tuple(y0.shape)}"
    )


    # training loop
    for ep in range(start_epoch, training_cfg["epochs"] + 1):
        t0 = time.time()
        train_loss = run_epoch(
            model, train_loader, dim, optimizer, device, ep, stats
        )
        test_loss = run_epoch(
            model, test_loader, dim, None, device, ep, stats
        )
        logger.info(
            f"[Epoch {ep:03d}] "
            f"train nRMSE={train_loss:.6f}, "
            f"test nRMSE={test_loss:.6f}, "
            f"time={time.time()-t0:.1f}s"
        )

        if save_best and test_loss < best:
            best = test_loss
            save_checkpoint(ckpt_dir / f"{ckpt_prefix}_best.pt", model, optimizer, ep, best, config)
        if save_last:
            save_checkpoint(ckpt_dir / f"{ckpt_prefix}_last.pt", model, optimizer, ep, best, config)
        if save_every > 0 and ep % save_every == 0:
            save_checkpoint(ckpt_dir / f"{ckpt_prefix}_epoch{ep:03d}.pt", model, optimizer, ep, best, config)


if __name__ == "__main__":
    main()
