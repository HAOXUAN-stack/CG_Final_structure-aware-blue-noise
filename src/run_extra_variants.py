"""Extra variants for the triple comparison figure (BNOT vs ours vs manual).

Runs the 'manual' method (Li-et-al-style, hand-drawn constant 45-degree
direction field) alongside the standard bnot/full runs on a few representative
images, saving raw points and an extra_metrics.csv. Independent of the main
batch so it can be run or re-run at any time.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from saot import Config, optimize_saot, normalize_density, minimum_distance_stats, structure_alignment
from datasets import make_images

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["bnot", "full", "manual"]


def run_task(task):
    name, method, seed, soft = task
    rho = normalize_density(make_images()[name])
    cfg = Config(n_points=120, n_outer=16, weight_maxiter=60,
                 lambda_aniso=0.04, lambda_edge=0.005, lambda_dereg=32.0,
                 aniso_strength=1.5, seed=seed, soft_entropy=soft)
    result = optimize_saot(rho, cfg, method)
    stats = result["stats"]
    stats.update(minimum_distance_stats(result["points"], rho.shape))
    stats.update(structure_alignment(result["points"], result["structure"]))
    stats["image"] = name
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", nargs="+",
                        default=["sharp_edge", "diagonal_bands", "camera"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--soft", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    tasks = [(name, method, seed, args.soft)
             for name in args.images for method in METHODS for seed in range(args.seeds)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_task, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            rows.append(fut.result())
            print(f"[{i}/{len(tasks)}] {rows[-1]['image']} {rows[-1]['method']} seed={rows[-1]['seed']}", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "extra_metrics.csv", index=False)
    print("Saved extra_metrics.csv")


if __name__ == "__main__":
    main()
