"""Generate comparison plots from generated dataset logs."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

try:
    import matplotlib.pyplot as plt
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"matplotlib is required to plot results: {exc}")


RESULTS_DIR = Path("results")
DEFAULT_DATASETS = ("advection", "burgers", "diffusion")


def _latest_run_dir(prefix: str) -> Path | None:
    candidates = [p for p in RESULTS_DIR.glob(f"{prefix}_*") if p.is_dir()]
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: p.name)[-1]


def _resolve_log(run_dir: Path) -> Path | None:
    log = run_dir / f"{run_dir.name}.log"
    if log.exists():
        return log
    logs = list(run_dir.glob("*.log"))
    if logs:
        return logs[0]
    return None


def _parse_fno_log(path: Path) -> tuple[list[int], list[float], list[float]]:
    epochs: list[int] = []
    train_vals: list[float] = []
    test_vals: list[float] = []
    pat = re.compile(r"\[Epoch (\d+)\]\s+train nRMSE=([0-9.]+),\s+test nRMSE=([0-9.]+)")
    for line in path.read_text().splitlines():
        m = pat.search(line)
        if not m:
            continue
        epochs.append(int(m.group(1)))
        train_vals.append(float(m.group(2)))
        test_vals.append(float(m.group(3)))
    return epochs, train_vals, test_vals


def _normalize_dataset(name: str) -> str:
    name = name.strip()
    if name.startswith("gen_"):
        name = name[4:]
    return name


def _parse_multi_log(
    path: Path,
) -> tuple[list[int], list[float], dict[str, tuple[list[int], list[float]]]]:
    train_epochs: list[int] = []
    train_vals: list[float] = []
    test_curves: dict[str, tuple[list[int], list[float]]] = {}
    pat = re.compile(r"\[Epoch (\d+)\]\s+train nRMSE=([0-9.]+)\s+\|\s+test (.*)\|\s+time")
    for line in path.read_text().splitlines():
        m = pat.search(line)
        if not m:
            continue
        epoch = int(m.group(1))
        train_epochs.append(epoch)
        train_vals.append(float(m.group(2)))
        parts = m.group(3).split("|")
        for part in parts:
            part = part.strip()
            if ":" not in part:
                continue
            name, val = part.split(":", 1)
            name = _normalize_dataset(name)
            val_f = float(val)
            if name not in test_curves:
                test_curves[name] = ([], [])
            test_curves[name][0].append(epoch)
            test_curves[name][1].append(val_f)
    return train_epochs, train_vals, test_curves


def _best_val(vals: list[float]) -> float | None:
    if not vals:
        return None
    return float(min(vals))


def _plot_bar_compare(output_dir: Path, fno_best: dict[str, float], uni_best: dict[str, float]) -> None:
    labels = list(DEFAULT_DATASETS)
    fno_vals = [fno_best.get(label, np.nan) for label in labels]
    uni_vals = [uni_best.get(label, np.nan) for label in labels]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x - width / 2, fno_vals, width, label="FNO single")
    ax.bar(x + width / 2, uni_vals, width, label="Unisolver multi")
    ax.set_ylabel("best test nRMSE")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Generated Datasets: FNO(single) vs Unisolver(multi)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "gen_compare_bar.png", dpi=150)
    plt.close(fig)


def _plot_test_curves(
    output_dir: Path,
    fno_logs: dict[str, dict[str, list[float]]],
    uni_tests: dict[str, tuple[list[int], list[float]]],
) -> None:
    labels = list(DEFAULT_DATASETS)
    fig, axes = plt.subplots(1, len(labels), figsize=(12.6, 4.2), sharey=False)
    if len(labels) == 1:
        axes = [axes]
    for idx, label in enumerate(labels):
        ax = axes[idx]
        fno = fno_logs.get(label)
        if fno and fno["epochs"]:
            ax.plot(fno["epochs"], fno["test"], label="FNO single")
        uni = uni_tests.get(label)
        if uni:
            ax.plot(uni[0], uni[1], label="Unisolver multi")
        ax.set_title(f"{label} test")
        ax.set_xlabel("epoch")
        ax.set_ylabel("nRMSE")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "gen_compare_test_curves.png", dpi=150)
    plt.close(fig)


def main() -> int:
    multi_dir = _latest_run_dir("gen_multi_unisolver")
    if not multi_dir:
        print("no gen_multi_unisolver run found under results/")
        return 1

    plots_dir = multi_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    fno_map = {
        "gen_advection_fno": "advection",
        "gen_burgers_fno": "burgers",
        "gen_diffusion_fno": "diffusion",
    }

    fno_logs: dict[str, dict[str, list[float]]] = {}
    fno_best: dict[str, float] = {}
    for prefix, dataset in fno_map.items():
        run_dir = _latest_run_dir(prefix)
        if not run_dir:
            continue
        log = _resolve_log(run_dir)
        if not log:
            continue
        epochs, train_vals, test_vals = _parse_fno_log(log)
        fno_logs[dataset] = {"epochs": epochs, "train": train_vals, "test": test_vals}
        best = _best_val(test_vals)
        if best is not None:
            fno_best[dataset] = best

    multi_log = _resolve_log(multi_dir)
    if not multi_log:
        print(f"no log found in {multi_dir}")
        return 1
    _, _, uni_tests = _parse_multi_log(multi_log)
    uni_best = {name: _best_val(vals[1]) for name, vals in uni_tests.items() if vals[1]}

    if fno_best and uni_best:
        _plot_bar_compare(plots_dir, fno_best, uni_best)

    if fno_logs and uni_tests:
        _plot_test_curves(plots_dir, fno_logs, uni_tests)

    print(f"plots saved to: {plots_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
