"""Structure-aware capacity-constrained blue-noise sampling on a pixel grid.

This module is an independent, reproducible implementation of the proposal's
block-coordinate idea. It is not the original BNOT C++/CGAL code.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import time
import numpy as np
from scipy import ndimage, optimize
from scipy.spatial import cKDTree, distance


@dataclass
class Config:
    n_points: int = 144
    n_outer: int = 16
    weight_maxiter: int = 70
    weight_gtol: float = 2e-5
    lambda_aniso: float = 0.20
    lambda_edge: float = 0.06
    aniso_strength: float = 0.75
    histogram_bins: int = 8
    gradient_adaptive_edge: bool = True
    seed: int = 0


@dataclass
class StructureField:
    theta: np.ndarray
    coherence: np.ndarray
    gradient_magnitude: np.ndarray
    grad_g_x: np.ndarray
    grad_g_y: np.ndarray


def normalize_density(image: np.ndarray, floor: float = 0.035) -> np.ndarray:
    """Convert a grayscale intensity image to a positive ink-density field."""
    image = np.asarray(image, dtype=np.float64)
    image = (image - image.min()) / max(np.ptp(image), 1e-12)
    rho = 1.0 - image
    rho = rho / max(rho.max(), 1e-12)
    return np.clip(rho + floor, floor, None)


def compute_structure(rho: np.ndarray) -> StructureField:
    smooth = ndimage.gaussian_filter(rho, 0.9, mode="reflect")
    gy, gx = np.gradient(smooth)
    jxx = ndimage.gaussian_filter(gx * gx, 1.8, mode="reflect")
    jyy = ndimage.gaussian_filter(gy * gy, 1.8, mode="reflect")
    jxy = ndimage.gaussian_filter(gx * gy, 1.8, mode="reflect")
    # Major eigenvector is normal to an edge; tangent is the sampling direction.
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + np.pi / 2.0
    root = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2)
    coherence = root / (jxx + jyy + 1e-10)
    coherence = np.clip(coherence, 0.0, 1.0)
    coherence[coherence < 0.035] = 0.0
    gmag = np.hypot(gx, gy)
    scale = np.percentile(gmag, 98)
    if scale > 1e-12:
        gmag = np.clip(gmag / scale, 0.0, 1.0)
    else:
        gmag.fill(0.0)
    ggy, ggx = np.gradient(gmag)
    return StructureField(theta, coherence, gmag, ggx, ggy)


def pixel_grid(shape: tuple[int, int]):
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    points = np.column_stack((xx.ravel() + 0.5, yy.ravel() + 0.5))
    return points


def initial_points(rho: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    h, w = rho.shape
    flat = rho.ravel()
    ids = rng.choice(flat.size, size=n, replace=True, p=flat / flat.sum())
    y, x = np.divmod(ids, w)
    return np.column_stack((x + rng.random(n), y + rng.random(n)))


def bilinear(field: np.ndarray, x: np.ndarray) -> np.ndarray:
    # Coordinates are pixel-center based; map_coordinates uses index coordinates.
    return ndimage.map_coordinates(
        field, [x[:, 1] - 0.5, x[:, 0] - 0.5], order=1, mode="nearest"
    )


class RasterPowerDiagram:
    def __init__(self, rho: np.ndarray):
        self.rho = np.asarray(rho, dtype=np.float64)
        self.shape = rho.shape
        self.pixels = pixel_grid(self.shape)
        self.flat_rho = self.rho.ravel()
        self.total_mass = float(self.flat_rho.sum())
        self.p2 = np.einsum("ij,ij->i", self.pixels, self.pixels)

    def assign(self, x: np.ndarray, w: np.ndarray | None = None):
        n = len(x)
        if w is None:
            w = np.zeros(n)
        d2 = self.p2[:, None] + np.einsum("ij,ij->i", x, x)[None, :] - 2.0 * self.pixels @ x.T
        power = d2 - w[None, :]
        labels = np.argmin(power, axis=1)
        rows = np.arange(len(self.pixels))
        chosen_d2 = d2[rows, labels]
        transport = float(np.dot(self.flat_rho, chosen_d2))
        weighted_mass = self.flat_rho
        masses = np.bincount(labels, weights=weighted_mass, minlength=n)
        mx = np.bincount(labels, weights=weighted_mass * self.pixels[:, 0], minlength=n)
        my = np.bincount(labels, weights=weighted_mass * self.pixels[:, 1], minlength=n)
        bary = np.column_stack((mx, my)) / np.maximum(masses[:, None], 1e-12)
        bary[masses <= 1e-12] = x[masses <= 1e-12]
        return labels, d2, transport, masses, bary

    def solve_weights(self, x: np.ndarray, m: float, w0: np.ndarray | None = None):
        n = len(x)
        if w0 is None:
            w0 = np.zeros(n)
        evaluations = 0

        def objective(w):
            nonlocal evaluations
            evaluations += 1
            labels, _, transport, masses, _ = self.assign(x, w)
            # BNOT scalar functional F; scipy minimizes -F.
            f = transport - np.dot(w, masses) + m * np.sum(w)
            grad = m - masses
            return -f, -grad

        result = optimize.minimize(
            objective,
            np.asarray(w0, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": 70,
                "gtol": 2e-5 * m,
                "ftol": 1e-13,
                "maxls": 30,
                "maxcor": 15,
            },
        )
        w = result.x - np.mean(result.x)
        labels, d2, transport, masses, bary = self.assign(x, w)
        return w, (labels, d2, transport, masses, bary), result, evaluations


def cell_entropy(labels: np.ndarray, rho_flat: np.ndarray, n: int, bins: int) -> np.ndarray:
    density_bin = np.minimum((rho_flat * bins).astype(int), bins - 1)
    joint = labels * bins + density_bin
    hist = np.bincount(joint, weights=rho_flat, minlength=n * bins).reshape(n, bins)
    p = hist / np.maximum(hist.sum(axis=1, keepdims=True), 1e-12)
    safe_p = np.maximum(p, 1e-12)
    terms = np.where(p > 1e-12, -p * np.log(safe_p), 0.0)
    return terms.sum(axis=1) / np.log(bins)


class PairAnisotropy:
    """Fixed-structure quadratic pair potential for one position substep."""
    def __init__(self, x, theta, coherence, scales, strength):
        self.n = len(x)
        self.ii, self.jj = np.triu_indices(self.n, 1)
        cpair = np.sqrt(np.clip(coherence[self.ii] * coherence[self.jj], 0.0, 1.0))
        self.active = cpair > 0.015
        self.ii = self.ii[self.active]
        self.jj = self.jj[self.active]
        self.cpair = cpair[self.active]
        # Average unoriented directions using the double-angle representation.
        z = np.exp(2j * theta[self.ii]) + np.exp(2j * theta[self.jj])
        angles = 0.5 * np.angle(z)
        self.t = np.column_stack((np.cos(angles), np.sin(angles)))
        self.normal = np.column_stack((-self.t[:, 1], self.t[:, 0]))
        sp = 0.5 * (scales[self.ii] + scales[self.jj])
        anis = 1.0 + strength * self.cpair
        # A decaying repulsion is weaker along the tangent when its parallel
        # scale is smaller: equal-distance tangent pairs then have larger q^2
        # and therefore lower potential. This implements the proposal's goal.
        self.sigma_parallel = sp / anis
        self.sigma_perp = sp * anis
        self.s2 = sp * sp

    def value(self, x):
        if len(self.ii) == 0:
            return 0.0
        d = x[self.ii] - x[self.jj]
        q2 = self._q2(d)
        return float(np.sum(self.cpair * self.s2 * np.exp(-0.5 * q2)))

    def _q2(self, d):
        dt = np.einsum("ij,ij->i", d, self.t)
        dn = np.einsum("ij,ij->i", d, self.normal)
        return (dt / self.sigma_parallel) ** 2 + (dn / self.sigma_perp) ** 2

    def gradient(self, x):
        grad = np.zeros_like(x)
        if len(self.ii) == 0:
            return grad
        d = x[self.ii] - x[self.jj]
        q2 = self._q2(d)
        dt = np.einsum("ij,ij->i", d, self.t)
        dn = np.einsum("ij,ij->i", d, self.normal)
        ad = (dt / self.sigma_parallel ** 2)[:, None] * self.t + (dn / self.sigma_perp ** 2)[:, None] * self.normal
        g = -(self.cpair * self.s2 * np.exp(-0.5 * q2))[:, None] * ad
        np.add.at(grad, self.ii, g)
        np.add.at(grad, self.jj, -g)
        return grad


def _position_value(x, masses, bary, target_m, pair, lam_a, lam_e, edge_scales, entropy, edge_weight_mode, structure):
    transport = np.sum(masses * np.sum((x - bary) ** 2, axis=1)) / (2.0 * target_m)
    aniso = pair.value(x) if lam_a != 0 else 0.0
    if lam_e != 0:
        a = bilinear(structure.gradient_magnitude, x)
        if not edge_weight_mode:
            a = np.full_like(a, np.mean(structure.gradient_magnitude))
        edge = np.sum(edge_scales * a * entropy)
    else:
        edge = 0.0
    return transport + lam_a * aniso + lam_e * edge


def optimize_saot(rho: np.ndarray, config: Config, method: str = "full"):
    """Optimize a point set.

    method: 'wcs', 'bnot', 'aniso', 'entropy', 'full', or 'fixed_edge'.
    """
    start_time = time.perf_counter()
    rng = np.random.default_rng(config.seed)
    diagram = RasterPowerDiagram(rho)
    structure = compute_structure(rho)
    n = config.n_points
    target_m = diagram.total_mass / n
    x = initial_points(rho, n, rng)
    w = np.zeros(n)
    history = []
    weight_evaluations = 0
    final_weight_iterations = 0

    lam_a = config.lambda_aniso if method in ("aniso", "full", "fixed_edge") else 0.0
    lam_e = config.lambda_edge if method in ("entropy", "full", "fixed_edge") else 0.0
    adaptive = config.gradient_adaptive_edge and method != "fixed_edge"
    use_weights = method != "wcs"

    for outer in range(config.n_outer + 1):
        if use_weights:
            # Warm starts reduce runtime; centering removes the null-space gauge.
            w0 = w if outer > 0 else np.zeros(n)
            # Inline options are set explicitly so Config controls the solver.
            evaluations = 0
            def objective(wv):
                nonlocal evaluations
                evaluations += 1
                labels, _, transport, masses, _ = diagram.assign(x, wv)
                f = transport - np.dot(wv, masses) + target_m * np.sum(wv)
                return -f, masses - target_m
            result = optimize.minimize(
                objective, w0, method="L-BFGS-B", jac=True,
                options={"maxiter": config.weight_maxiter, "gtol": config.weight_gtol * target_m,
                         "ftol": 1e-13, "maxls": 30, "maxcor": 15},
            )
            w = result.x - result.x.mean()
            weight_evaluations += evaluations
            final_weight_iterations = int(result.nit)
        else:
            w = np.zeros(n)
        labels, _, transport, masses, bary = diagram.assign(x, w)
        entropy = cell_entropy(labels, diagram.flat_rho, n, config.histogram_bins)
        cap_rms = float(np.sqrt(np.mean(((masses - target_m) / target_m) ** 2)))
        history.append({"outer": outer, "transport": transport, "capacity_rms": cap_rms,
                        "elapsed": time.perf_counter() - start_time})
        if outer == config.n_outer:
            break

        rho_x = np.maximum(bilinear(rho, x), 1e-6)
        scales = np.sqrt(target_m / rho_x)
        theta_x = bilinear(structure.theta, x)
        # Interpolate unoriented angles robustly.
        z = bilinear(np.exp(2j * structure.theta).real, x) + 1j * bilinear(np.exp(2j * structure.theta).imag, x)
        theta_x = 0.5 * np.angle(z)
        coherence_x = bilinear(structure.coherence, x)
        pair = PairAnisotropy(x, theta_x, coherence_x, scales, config.aniso_strength)
        edge_scales = scales ** 2

        grad = (masses[:, None] / target_m) * (x - bary)
        grad += lam_a * pair.gradient(x)
        if lam_e != 0:
            a_x = bilinear(structure.gradient_magnitude, x)
            if not adaptive:
                a_x[:] = np.mean(structure.gradient_magnitude)
                hgx = np.zeros(n)
                hgy = np.zeros(n)
            else:
                hgx = bilinear(structure.grad_g_x, x)
                hgy = bilinear(structure.grad_g_y, x)
            grad += lam_e * edge_scales[:, None] * entropy[:, None] * np.column_stack((hgx, hgy))

        value0 = _position_value(x, masses, bary, target_m, pair, lam_a, lam_e,
                                 edge_scales, entropy, adaptive, structure)
        direction = -grad
        directional = float(np.sum(grad * direction))
        step = 1.0
        accepted = False
        for _ in range(14):
            trial = x + step * direction
            trial[:, 0] = np.clip(trial[:, 0], 0.05, rho.shape[1] - 0.05)
            trial[:, 1] = np.clip(trial[:, 1], 0.05, rho.shape[0] - 0.05)
            value1 = _position_value(trial, masses, bary, target_m, pair, lam_a, lam_e,
                                     edge_scales, entropy, adaptive, structure)
            if value1 <= value0 + 1e-4 * step * directional + 1e-12:
                accepted = True
                break
            step *= 0.5
        if not accepted or not np.isfinite(value1):
            step = 0.0
            trial = x
        x = trial
        history[-1]["position_step"] = step
        history[-1]["augmented_substep_value"] = value0

    runtime = time.perf_counter() - start_time
    labels, d2, transport, masses, bary = diagram.assign(x, w)
    entropy = cell_entropy(labels, diagram.flat_rho, n, config.histogram_bins)
    stats = {
        "method": method,
        "seed": config.seed,
        "n_points": n,
        "runtime_seconds": runtime,
        "outer_iterations": config.n_outer,
        "weight_evaluations": weight_evaluations,
        "last_newton_iterations": final_weight_iterations,
        "transport_cost": float(transport),
        "transport_per_mass": float(transport / diagram.total_mass),
        "target_capacity": float(target_m),
        "capacity_rms_percent": float(100 * np.sqrt(np.mean(((masses - target_m) / target_m) ** 2))),
        "capacity_max_percent": float(100 * np.max(np.abs(masses - target_m) / target_m)),
        "mean_cell_entropy": float(np.mean(entropy)),
        "mean_step": float(np.mean([h.get("position_step", 0.0) for h in history[:-1]])),
    }
    return {"points": x, "weights": w, "labels": labels.reshape(rho.shape),
            "masses": masses, "barycenters": bary, "structure": structure,
            "stats": stats, "history": history, "config": asdict(config)}


def minimum_distance_stats(x: np.ndarray, shape: tuple[int, int]):
    if len(x) < 2:
        return {"min_distance": 0.0, "normalized_min_distance": 0.0,
                "mean_nn_distance": 0.0, "cv_nn_distance": 0.0}
    nn = cKDTree(x).query(x, k=2)[0][:, 1]
    dmin = float(nn.min())
    area = shape[0] * shape[1]
    hex_spacing = np.sqrt(2.0 * area / (np.sqrt(3.0) * len(x)))
    return {"min_distance": dmin, "normalized_min_distance": dmin / hex_spacing,
            "mean_nn_distance": float(nn.mean()), "cv_nn_distance": float(nn.std() / nn.mean())}


def structure_alignment(x: np.ndarray, structure: StructureField):
    """Coherence-weighted nearest-neighbor angle error in degrees (0 is best)."""
    n = len(x)
    k = min(7, n)
    dists, ids = cKDTree(x).query(x, k=k)
    coh = bilinear(structure.coherence, x)
    z = bilinear(np.exp(2j * structure.theta).real, x) + 1j * bilinear(np.exp(2j * structure.theta).imag, x)
    theta = 0.5 * np.angle(z)
    errors, weights = [], []
    for i in range(n):
        if coh[i] < 0.04:
            continue
        t = np.array([np.cos(theta[i]), np.sin(theta[i])])
        for j, dist in zip(ids[i, 1:], dists[i, 1:]):
            d = x[j] - x[i]
            norm = np.linalg.norm(d)
            if norm < 1e-10:
                continue
            cosine = abs(np.dot(d / norm, t))
            angle = np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0)))
            errors.append(angle)
            weights.append(coh[i] * np.exp(-0.5 * (dist / max(np.median(dists[:, 1]), 1e-6) * 0.7) ** 2))
    if not errors:
        return {"alignment_error_degrees": float("nan"), "alignment_effective_samples": 0}
    return {"alignment_error_degrees": float(np.average(errors, weights=weights)),
            "alignment_effective_samples": len(errors)}
