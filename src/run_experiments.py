"""Run all experiments and save raw points, convergence histories, and CSV metrics."""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from saot import (Config, optimize_saot, normalize_density, minimum_distance_stats,
                  structure_alignment)
from datasets import make_images, save_images
from metrics import reconstruction_metrics, point_periodogram, radial_spectrum

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["wcs", "bnot", "aniso", "entropy", "full", "fixed_edge", "dr", "dr_full"]
LAMBDA_DEREG = 32.0  # pilot on uniform density: cv_nn +23% vs BNOT at <0.6% capacity RMS


def run_main_task(task):
    name, method, seed, n_points, n_outer, soft = task
    image = make_images()[name]
    rho = normalize_density(image)
    cfg = Config(n_points=n_points, n_outer=n_outer, weight_maxiter=60,
                 lambda_aniso=0.04, lambda_edge=0.005, lambda_dereg=LAMBDA_DEREG,
                 aniso_strength=1.5, seed=seed, soft_entropy=soft)
    result = optimize_saot(rho, cfg, method)
    stats = result["stats"]
    stats.update(minimum_distance_stats(result["points"], rho.shape))
    stats.update(structure_alignment(result["points"], result["structure"]))
    stats.update(reconstruction_metrics(result["points"], rho))
    stats["image"] = name
    stats["coherence_mean"] = float(np.mean(result["structure"].coherence))
    out = ROOT / "results" / "points"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{name}_{method}_s{seed}"
    np.savez_compressed(out / f"{stem}.npz", points=result["points"], weights=result["weights"],
                        masses=result["masses"], labels=result["labels"].astype(np.int16),
                        theta=result["structure"].theta.astype(np.float32),
                        coherence=result["structure"].coherence.astype(np.float32),
                        rho=rho.astype(np.float32))
    with open(out / f"{stem}_history.json", "w") as f:
        json.dump(result["history"], f)
    return stats


def run_uniform_task(task):
    method, seed, n_points, n_outer, size = task
    rho = np.ones((size, size), dtype=float)
    if method == "random":
        rng = np.random.default_rng(seed)
        points = rng.random((n_points, 2)) * size
        result = {"points": points, "structure": None}
        stats = {"method": method, "seed": seed, "n_points": n_points,
                 "runtime_seconds": 0.0, "outer_iterations": 0,
                 "transport_per_mass": np.nan, "capacity_rms_percent": np.nan,
                 "capacity_max_percent": np.nan}
    else:
        cfg = Config(n_points=n_points, n_outer=n_outer, weight_maxiter=70, seed=seed,
                     lambda_dereg=LAMBDA_DEREG)
        result = optimize_saot(rho, cfg, method)
        stats = result["stats"]
    stats.update(minimum_distance_stats(x=result["points"], shape=rho.shape))
    stats["image"] = "uniform"
    power = point_periodogram(result["points"], rho.shape)
    freq, radial, anisotropy = radial_spectrum(power)
    out = ROOT / "results" / "uniform"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"uniform_{method}_s{seed}.npz",
                        points=result["points"], power=power.astype(np.float32),
                        frequency=freq, radial=radial, anisotropy=anisotropy)
    band = (freq >= 8) & (freq <= 24)
    stats["spectral_anisotropy_8_24"] = float(np.nanmean(anisotropy[band]))
    low = (freq >= 1) & (freq <= 5)
    stats["low_frequency_power_1_5"] = float(np.nanmean(radial[low]))
    return stats


def parallel_map(function, tasks, workers):
    rows = []
    if workers <= 1:
        for i, task in enumerate(tasks, 1):
            row = function(task)
            rows.append(row)
            print(f"[{i}/{len(tasks)}] {row.get('image')} {row['method']} seed={row['seed']}", flush=True)
        return rows
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(function, task): task for task in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(f"[{i}/{len(tasks)}] {row.get('image')} {row['method']} seed={row['seed']}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["main", "uniform", "all"], default="all")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--points", type=int, default=120)
    parser.add_argument("--outer", type=int, default=16)
    parser.add_argument("--soft", action="store_true",
                        help="use the differentiable soft cell entropy (fixed-edge ablation becomes a genuine ablation)")
    parser.add_argument("--out-suffix", default="",
                        help="suffix for output CSV filenames, e.g. '_soft'; keeps legacy results intact")
    parser.add_argument("--images", nargs="+", default=None,
                        help="subset of image names to run (default: all); main mode merges into the existing CSV")
    args = parser.parse_args()
    ROOT.joinpath("results").mkdir(exist_ok=True)
    ROOT.joinpath("figures").mkdir(exist_ok=True)
    images = make_images()
    save_images(images, ROOT / "data")
    start = time.time()
    if args.mode in ("main", "all"):
        names = list(images) if args.images is None else [n for n in args.images if n in images]
        tasks = [(name, method, seed, args.points, args.outer, args.soft)
                 for name in names for method in METHODS for seed in range(args.seeds)]
        rows = parallel_map(run_main_task, tasks, args.workers)
        df = pd.DataFrame(rows).sort_values(["image", "method", "seed"])
        out_csv = ROOT / "results" / f"main_metrics{args.out_suffix}.csv"
        if args.images is not None and out_csv.exists():
            # Incremental merge: replace rows for the images we just ran.
            old = pd.read_csv(out_csv)
            keys = ["image", "method", "seed"]
            old = old[~old.set_index(keys).index.isin(df.set_index(keys).index)]
            df = pd.concat([old, df]).sort_values(["image", "method", "seed"])
        df.to_csv(out_csv, index=False)
        print(f"Saved {len(df)} main runs", flush=True)
    if args.mode in ("uniform", "all"):
        tasks = [(method, seed, 256, 20, 96)
                 for method in ["random", "wcs", "bnot", "dr", "dr_full"]
                 for seed in range(5)]
        rows = parallel_map(run_uniform_task, tasks, args.workers)
        df = pd.DataFrame(rows).sort_values(["method", "seed"])
        df.to_csv(ROOT / "results" / f"uniform_metrics{args.out_suffix}.csv", index=False)
        print(f"Saved {len(df)} uniform runs", flush=True)
    print(f"Total elapsed: {time.time() - start:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
