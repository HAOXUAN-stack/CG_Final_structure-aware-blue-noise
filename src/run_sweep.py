"""Focused regularization-weight sensitivity experiments."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from saot import Config, optimize_saot, normalize_density, minimum_distance_stats, structure_alignment
from datasets import make_images
from metrics import reconstruction_metrics

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ["sharp_edge", "directional_wave", "concentric_rings"]


def task_run(task):
    image_name, sweep_type, value, seed, soft = task
    rho = normalize_density(make_images()[image_name])
    la = value if sweep_type == "anisotropy" else 0.04
    le = value if sweep_type == "entropy" else 0.005
    ld = value if sweep_type == "dereg" else 2.0
    cfg = Config(n_points=120, n_outer=16, weight_maxiter=60,
                 lambda_aniso=la, lambda_edge=le, lambda_dereg=ld,
                 aniso_strength=1.5, seed=seed, soft_entropy=soft)
    result = optimize_saot(rho, cfg, "full")
    row = result["stats"]
    row.update(minimum_distance_stats(result["points"], rho.shape))
    row.update(structure_alignment(result["points"], result["structure"]))
    row.update(reconstruction_metrics(result["points"], rho))
    row.update({"image": image_name, "sweep_type": sweep_type, "parameter_value": value})
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--soft", action="store_true")
    parser.add_argument("--out-suffix", default="")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    tasks = []
    for sweep_type, values in [("anisotropy", [0.0, 0.02, 0.04, 0.08, 0.16]),
                               ("entropy", [0.0, 0.002, 0.005, 0.01, 0.02]),
                               ("dereg", [0.0, 1.0, 2.0, 4.0, 8.0])]:
        for image in IMAGES:
            for value in values:
                for seed in range(3):
                    tasks.append((image, sweep_type, value, seed, args.soft))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(task_run, task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            print(f"[{i}/{len(tasks)}] complete", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / f"sweep_metrics{args.out_suffix}.csv", index=False)


if __name__ == "__main__":
    main()
