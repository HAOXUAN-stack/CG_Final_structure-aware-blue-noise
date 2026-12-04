# Structure-Aware Optimal-Transport Blue Noise

Reproducible code and raw results for the experimental report **Structure-Aware Optimal-Transport Blue Noise Sampling via Anisotropic and Entropy Regularization**.

## What is implemented

- A rasterized power-diagram solver with capacity weights optimized by L-BFGS-B.
- Weighted centroidal Voronoi stippling (WCS) and BNOT-Raster baselines.
- Structure-tensor tangent fields and coherence estimates.
- Anisotropic pair repulsion (SAOT-A).
- Gradient-adaptive cell-histogram entropy regularization (SAOT-E).
- Combined SAOT-Full and a fixed-edge-weight ablation.
- Capacity, transport, nearest-neighbor, structure-alignment, reconstruction, runtime, and spectral metrics.
- Oriented-stroke stippling and power-cell visualizations.

This is an independent research implementation, **not** the original BNOT C++/CGAL code. Capacity is enforced up to raster quadrature precision, not to continuous mathematical exactness. The original BNOT heuristic regularity-breaking routine and Li et al.'s anisotropic sampler are not reproduced.

## Environment

Python 3.12 with NumPy, SciPy, pandas, Matplotlib, scikit-image, and Pillow. No network access or external dataset download is needed: the four natural/test images are shipped by scikit-image and the other four inputs are generated synthetically.

## Reproduce everything

From this directory:

```bash
PYTHONPATH=src python3 src/run_experiments.py --mode all --workers 2
PYTHONPATH=src python3 src/run_sweep.py
PYTHONPATH=src python3 src/make_figures.py
```

The default main experiment uses 8 images, 120 points, 16 outer iterations, and seeds 0–2. The uniform spectral experiment uses 256 points, 20 outer iterations, and seeds 0–4. Set `--workers 1` for serial execution.

Run a smaller smoke test:

```bash
PYTHONPATH=src python3 src/run_experiments.py --mode main --workers 1 --seeds 1 --points 60 --outer 4
```

Do not overwrite the supplied raw results if you want to compare against the report; copy the project first.

## Directory map

- `src/saot.py`: solver, structure field, energy terms, alignment and distance metrics.
- `src/datasets.py`: synthetic and standard grayscale inputs.
- `src/metrics.py`: reconstruction and spectral measurements.
- `src/run_experiments.py`: main and uniform experiment drivers.
- `src/run_sweep.py`: focused anisotropy and entropy weight sensitivity runs.
- `src/make_figures.py`: plots and paired statistical tables.
- `results/main_metrics.csv`: 144 main runs.
- `results/uniform_metrics.csv`: 15 uniform runs.
- `results/points/`: raw positions, weights, capacities, labels, structure fields, and convergence histories.
- `results/uniform/`: point sets and periodograms.
- `figures/`: all report figures.
- `data/`: benchmark density inputs.

## Method labels

| Label | Meaning |
|---|---|
| WCS | Voronoi/Lloyd stippling without capacity weights |
| BNOT-Raster | Alternating capacity weights and centroidal transport updates |
| SAOT-A | BNOT-Raster plus anisotropic pair repulsion |
| SAOT-E | BNOT-Raster plus edge-aware entropy regularization |
| SAOT-Full | Both proposed regularizers |
| SAOT-FixedEdge | Full model with a constant edge weight instead of gradient adaptation |

## Important interpretation notes

The entropy histogram is held fixed within each position substep. Consequently, the fixed-edge ablation has zero positional entropy gradient and should reduce to SAOT-A; this is a diagnostic of the current formulation, not an implementation error. On constant density both new terms vanish, so SAOT-Full cannot by itself solve generic blue-noise de-regularity. The report discusses these limitations explicitly.
