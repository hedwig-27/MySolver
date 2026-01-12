import h5py
import numpy as np


# =========================
# Config: modify here
# =========================

DATASET = "../UPS/datasets/2D_CFD_Rand_M0.1_Eta0.1_Zeta0.1_periodic_128_Train.hdf5"
# DATASET = "../UPS/datasets/2D_rdb_NA_NA.h5"
# DATASET = "../UPS/datasets/1D_diff-sorp_NA_NA.h5"
# DATASET = "../UPS/datasets/1D_Advection_Sols_beta0.4.hdf5"
# DATASET = "../UPS/datasets/1D_Burgers_Sols_Nu0.001.hdf5"


# For .h5 sample-per-group files only:
SHOW_HEAD = 10          # show first N group names
SHOW_TAIL = 10          # show last N group names
EXAMPLE_GROUPS = 3      # how many groups to inspect in detail
RANDOM_SEED = 0         # for picking extra example groups


# =========================
# Helpers
# =========================
def _short_list(keys, head=10, tail=10):
    keys = list(keys)
    if len(keys) <= head + tail:
        return keys
    return keys[:head] + ["..."] + keys[-tail:]


def inspect_pdebench_like(f: h5py.File):
    keys = list(f.keys())
    print("Detected: PDEBench-like (top-level tensor/x-coordinate/t-coordinate).")
    print("Top-level keys:", keys)

    def show(name):
        obj = f[name]
        if isinstance(obj, h5py.Dataset):
            print(f"- {name}: Dataset shape={obj.shape}, dtype={obj.dtype}")
        else:
            print(f"- {name}: Group keys={list(obj.keys())}")

    for k in keys:
        show(k)

    for k in ["tensor", "x-coordinate", "y-coordinate", "z-coordinate", "t-coordinate"]:
        if k in f and isinstance(f[k], h5py.Dataset):
            arr = f[k][()]
            print(f"\n[{k}] shape={arr.shape}, dtype={arr.dtype}")
            if arr.ndim == 1:
                print(f"[{k}] min={arr.min()}, max={arr.max()}")
            else:
                print(f"[{k}] sample slice: {arr.reshape(-1)[:10]}")
        else:
            print(f"\n[{k}] not found")


def inspect_group_per_sample_h5(f: h5py.File):
    keys = sorted(list(f.keys()))
    print("Detected: sample-per-group H5 (top-level many groups each with data/grid).")
    print(f"Top-level group count: {len(keys)}")
    print("Groups (head/tail):", _short_list(keys, head=SHOW_HEAD, tail=SHOW_TAIL))

    # choose example groups: first, middle, last + random extras (if needed)
    picks = []
    if len(keys) > 0:
        picks.append(keys[0])
    if len(keys) > 2:
        picks.append(keys[len(keys) // 2])
    if len(keys) > 1:
        picks.append(keys[-1])

    # add random picks if EXAMPLE_GROUPS > 3
    rng = np.random.default_rng(RANDOM_SEED)
    if EXAMPLE_GROUPS > len(picks) and len(keys) > 0:
        extra = EXAMPLE_GROUPS - len(picks)
        rand_ids = rng.choice(len(keys), size=min(extra, len(keys)), replace=False)
        for i in rand_ids:
            picks.append(keys[int(i)])

    # unique & trim
    seen = set()
    picks_uniq = []
    for p in picks:
        if p not in seen:
            seen.add(p)
            picks_uniq.append(p)
    picks = picks_uniq[:EXAMPLE_GROUPS]

    print(f"\nInspecting example groups ({len(picks)}): {picks}")

    for gname in picks:
        g = f[gname]
        print(f"\n== Group '{gname}' ==")
        print("Group keys:", list(g.keys()))

        # data
        if "data" in g and isinstance(g["data"], h5py.Dataset):
            d = g["data"]
            print(f"- data: shape={d.shape}, dtype={d.dtype}")
            # preview slice without printing too much
            arr = d[()]
            print(f"  data preview: {arr.reshape(-1)[:10]}")
            if arr.ndim == 3:
                print("  hint: likely [t, x, v] or [t, x, ch]")
            elif arr.ndim == 4:
                print("  hint: likely [t, x, y, v] or [t, x, y, ch]")
            elif arr.ndim == 5:
                print("  hint: likely [t, x, y, z, v] or [t, x, y, z, ch]")
        else:
            print("- data: NOT FOUND")

        # grid
        if "grid" in g and isinstance(g["grid"], h5py.Group):
            gg = g["grid"]
            grid_keys = list(gg.keys())
            print(f"- grid: keys={grid_keys}")
            for kk in grid_keys:
                if isinstance(gg[kk], h5py.Dataset):
                    a = gg[kk][()]
                    # handle scalar grids too
                    if np.ndim(a) == 0:
                        print(f"  - grid/{kk}: scalar={a}")
                    else:
                        print(f"  - grid/{kk}: shape={a.shape}, dtype={a.dtype}, min={a.min()}, max={a.max()}")
        else:
            print("- grid: NOT FOUND")


def inspect(path: str):
    print(f"== Inspect: {path} ==")
    with h5py.File(path, "r") as f:
        keys = list(f.keys())

        # Heuristic 1: PDEBench-like
        if ("tensor" in keys) or ("x-coordinate" in keys) or ("t-coordinate" in keys):
            inspect_pdebench_like(f)
            return

        # Heuristic 2: sample-per-group like (peek a few keys)
        sample_keys = keys[: min(len(keys), 5)]
        group_like = 0
        for k in sample_keys:
            obj = f[k]
            if isinstance(obj, h5py.Group) and ("data" in obj.keys() or "grid" in obj.keys()):
                group_like += 1

        if group_like >= max(1, len(sample_keys) // 2):
            inspect_group_per_sample_h5(f)
            return

        # Fallback
        print("Detected: unknown structure. Printing compact top-level keys only.")
        keys_sorted = sorted(keys)
        print("Top-level keys:", _short_list(keys_sorted, head=SHOW_HEAD, tail=SHOW_TAIL))


if __name__ == "__main__":
    inspect(DATASET)
