"""Numerical and artifact checks for the delivered experiment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from saot import (Config, RasterPowerDiagram, PairAnisotropy, SoftCellEntropy,
                  DistanceEntropy, compute_structure, initial_points, cell_entropy,
                  bilinear, _position_value, optimize_saot, normalize_density)
from datasets import make_images

ROOT = Path(__file__).resolve().parents[1]


def finite_difference_check():
    rho = normalize_density(make_images(40)["directional_wave"])
    n = 24
    rng = np.random.default_rng(123)
    x = initial_points(rho, n, rng)
    structure = compute_structure(rho)
    diagram = RasterPowerDiagram(rho)
    target = diagram.total_mass / n
    labels, _, _, masses, bary = diagram.assign(x, np.zeros(n))
    entropy = cell_entropy(labels, diagram.flat_rho, n, 8)
    scales = np.sqrt(target / np.maximum(bilinear(rho, x), 1e-6))
    z = bilinear(np.exp(2j * structure.theta).real, x) + 1j * bilinear(np.exp(2j * structure.theta).imag, x)
    theta = 0.5 * np.angle(z)
    coherence = bilinear(structure.coherence, x)
    pair = PairAnisotropy(x, theta, coherence, scales, 1.5)
    la, le = 0.04, 0.005
    edge_scales = scales ** 2
    grad = masses[:, None] / target * (x - bary) + la * pair.gradient(x)
    agrad = np.column_stack((bilinear(structure.grad_g_x, x), bilinear(structure.grad_g_y, x)))
    grad += le * edge_scales[:, None] * entropy[:, None] * agrad
    direction = rng.normal(size=x.shape)
    direction /= np.linalg.norm(direction)
    eps = 1e-5
    args = (masses, bary, target, pair, la, le, edge_scales, entropy, True, structure)
    vp = _position_value(x + eps * direction, *args)
    vm = _position_value(x - eps * direction, *args)
    numeric = (vp - vm) / (2 * eps)
    analytic = float(np.sum(grad * direction))
    return {"analytic_directional_derivative": analytic,
            "finite_difference_directional_derivative": float(numeric),
            "absolute_error": float(abs(numeric - analytic)),
            "relative_error": float(abs(numeric - analytic) / max(abs(numeric), 1e-12))}


def soft_entropy_gradient_check():
    """Analytic soft-entropy gradient vs central finite differences."""
    rng = np.random.default_rng(0)
    rho = normalize_density(rng.random((24, 24)))
    n = 10
    diagram = RasterPowerDiagram(rho)
    w = rng.normal(size=n)
    w = w - w.mean()
    x = rng.random((n, 2)) * np.array(rho.shape[::-1])
    bins = 8
    temperature = 0.15 * (diagram.total_mass / n)
    cell_weights = np.abs(rng.normal(size=n))
    soft = SoftCellEntropy(diagram, x, w, bins, temperature)

    def energy(xx):
        return float(np.sum(cell_weights * SoftCellEntropy(diagram, xx, w, bins, temperature).H))

    eps = 1e-5
    numeric = np.zeros_like(x)
    for i in range(n):
        for d in range(2):
            xp, xm = x.copy(), x.copy()
            xp[i, d] += eps
            xm[i, d] -= eps
            numeric[i, d] = (energy(xp) - energy(xm)) / (2 * eps)
    analytic = soft.gradient(x, cell_weights)
    rel = np.max(np.abs(numeric - analytic)) / max(np.max(np.abs(numeric)), 1e-12)
    return {"relative_error": float(rel),
            "passed": bool(rel < 1e-5)}


def distance_entropy_gradient_check():
    """De-regularizer gradient: d/dx of -H_d vs central finite differences."""
    rng = np.random.default_rng(3)
    n = 24
    x = rng.random((n, 2)) * 50.0
    de = DistanceEntropy(x, bins=12, bandwidth_scale=0.12)
    lam = 2.0

    def energy(xx):
        return lam * (-de.value(xx))

    eps = 1e-5
    numeric = np.zeros_like(x)
    for i in range(n):
        for d in range(2):
            xp, xm = x.copy(), x.copy()
            xp[i, d] += eps
            xm[i, d] -= eps
            numeric[i, d] = (energy(xp) - energy(xm)) / (2 * eps)
    analytic = lam * (-de.gradient(x))
    rel = np.max(np.abs(numeric - analytic)) / max(np.max(np.abs(numeric)), 1e-12)
    return {"relative_error": float(rel), "passed": bool(rel < 1e-4)}


def main():
    checks = {"position_gradient": finite_difference_check(),
              "soft_entropy_gradient": soft_entropy_gradient_check(),
              "distance_entropy_gradient": distance_entropy_gradient_check()}
    rho = np.ones((20, 20))
    a = optimize_saot(rho, Config(n_points=12, n_outer=2, seed=5), "wcs")
    b = optimize_saot(rho, Config(n_points=12, n_outer=2, seed=5), "wcs")
    checks["deterministic_repeat"] = bool(np.array_equal(a["points"], b["points"]))
    diagram = RasterPowerDiagram(rho)
    labels, _, _, masses, _ = diagram.assign(a["points"], np.zeros(len(a["points"])))
    checks["mass_conservation_absolute_error"] = float(abs(masses.sum() - diagram.total_mass))
    main_path = ROOT / "results" / "main_metrics.csv"
    if main_path.exists():
        df = pd.read_csv(main_path)
        checks["main_run_count"] = int(len(df))
        checks["main_numeric_nan_count"] = int(df.select_dtypes(include=[np.number]).isna().sum().sum())
        checks["main_raw_point_archives"] = len(list((ROOT / "results" / "points").glob("*.npz")))
    # Central image derivatives and the local bilinear interpolant differ by a
    # small discretization error; transport and pair terms match to roundoff.
    checks["position_gradient_passed"] = checks["position_gradient"]["relative_error"] < 5e-3
    checks["soft_entropy_gradient_passed"] = checks["soft_entropy_gradient"]["passed"]
    checks["distance_entropy_gradient_passed"] = checks["distance_entropy_gradient"]["passed"]
    checks["all_core_checks_passed"] = bool(checks["position_gradient_passed"]
                                            and checks["soft_entropy_gradient_passed"]
                                            and checks["distance_entropy_gradient_passed"]
                                            and checks["deterministic_repeat"]
                                            and checks["mass_conservation_absolute_error"] < 1e-8)
    with open(ROOT / "results" / "validation.json", "w") as f:
        json.dump(checks, f, indent=2)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
