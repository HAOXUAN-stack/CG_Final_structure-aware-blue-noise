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
    # Differentiable cell entropy via softmax membership over power cells.
    # When False, the legacy (frozen-histogram) entropy is used, which has no
    # positional gradient and makes the fixed-edge ablation degenerate.
    soft_entropy: bool = False
    soft_temperature_scale: float = 0.15
    # Variational de-regularizer (L2): entropy of the nearest-neighbor
    # distance distribution. Minimizing -lambda_dereg * H_d maximizes the
    # diversity of nearest-neighbor spacings, which penalizes near-lattice
    # configurations while leaving the capacity constraints untouched.
    lambda_dereg: float = 0.0
    dereg_bins: int = 12
    dereg_bandwidth_scale: float = 0.12
    # Record point positions after every outer iteration (convergence animation).
    manual_angle: float = 0.7853981633974483
    record_frames: bool = False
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


class SoftCellEntropy:
    """Differentiable per-cell density-histogram entropy.

    Each pixel receives a softmax membership over the power cells
    (temperature-scaled negative power distance), so the per-cell entropy
    depends smoothly on the sample positions. This gives the edge
    regularization term a genuine positional gradient, including its
    constant-edge-weight (fixed_edge) ablation.

    Gradient (per sample i, with B_pb the fixed density-bin indicator of
    pixel p, C_ib = sum_p rho_p m_pi B_pb, P_ib = C_ib / C_i., and
    s_ib = dH_i/dC_ib = -(ln P_ib / log(bins) + H_i) / C_i.):

    The energy weights cells by c_i = edge_scales_i * a(x_i), so the total
    derivative must also account for x_i shifting the softmax denominator of
    every other cell's memberships (dm_pj/dx_i = m_pi (delta_ij - m_pj) * 2 (p - x_i) / T):

        d/dx_i sum_j c_j H_j = (2/T) sum_p rho_p m_pi (p - x_i) [c_i s_i(b(p)) - sum_j c_j m_pj s_j(b(p))]

    where T is the softmax temperature.
    """

    def __init__(self, diagram: "RasterPowerDiagram", x: np.ndarray, w: np.ndarray,
                 bins: int, temperature: float):
        self.bins = bins
        self.temperature = max(temperature, 1e-9)
        rho_flat = diagram.flat_rho
        self._rho = rho_flat
        self._pixels = diagram.pixels
        d2 = diagram.p2[:, None] + np.einsum("ij,ij->i", x, x)[None, :] - 2.0 * diagram.pixels @ x.T
        logits = -(d2 - w[None, :]) / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        m = np.exp(logits)
        m /= m.sum(axis=1, keepdims=True)  # pixels x n soft memberships
        self._m = m

        density_bin = np.minimum((rho_flat * bins).astype(int), bins - 1)
        onehot = np.zeros((rho_flat.size, bins))
        onehot[np.arange(rho_flat.size), density_bin] = 1.0

        counts = m.T @ (rho_flat[:, None] * onehot)  # n x bins
        total = np.maximum(counts.sum(axis=1, keepdims=True), 1e-12)
        p = counts / total
        safe_p = np.maximum(p, 1e-12)
        self.H = -(np.where(p > 1e-12, p * np.log(safe_p), 0.0)).sum(axis=1) / np.log(bins)

        # dH/dC pieces; because P_ib is normalized by C_i., the derivative
        # carries a cross-bin term, which simplifies to
        # s_ib = -(ln P_ib / logB + H_i) / C_i.
        s = -(np.log(safe_p) / np.log(bins) + self.H[:, None]) / total  # n x bins
        s[p <= 1e-12] = 0.0
        self._s_bin = s[:, density_bin]  # n x pixels (gather per-pixel bin column)

    def gradient(self, x: np.ndarray, cell_weights: np.ndarray) -> np.ndarray:
        """Full gradient of sum_j cell_weights_j * H_j with respect to x."""
        cs = cell_weights[:, None] * self._s_bin  # n x pixels
        h = (self._m * cs.T).sum(axis=1)  # pixels
        v = self._m * (cs.T - h[:, None])  # pixels x n
        v = v * self._rho[:, None]
        a = v.T @ self._pixels  # n x 2
        s_sum = v.sum(axis=0)  # n
        return (2.0 / self.temperature) * (a - s_sum[:, None] * x)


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


class DistanceEntropy:
    """Entropy of the nearest-neighbor distance distribution (D1 de-regularizer).

    Distances d_i to each sample's nearest neighbor are collected into a soft
    Gaussian histogram q_k over bins mu_k; the de-regularizer contributes
    -lambda_dereg * H_d to the energy, so minimizing the energy maximizes the
    entropy of the spacing distribution. Crystalline configurations concentrate
    d_i on one value (low H_d) and are penalized, while disordered blue-noise
    states keep a broad spacing distribution. The term is active on constant
    density and fully differentiable, so it works where the structure-driven
    regularizers vanish (the L2 gap in the proposal).

    Derivatives. With s_k = dH/dq_k = -(ln q_k / log K + H) (the cross-bin
    normalization term collapses because sum_k q_k = 1):

        dH/dd_i = sum_k s_k q_k * (-(d_i - mu_k) / sigma^2)

    NN pairs are frozen within one position substep (same convention as
    PairAnisotropy); distances are re-evaluated at line-search trials.
    """

    def __init__(self, x: np.ndarray, bins: int, bandwidth_scale: float):
        n = len(x)
        tree = cKDTree(x)
        self.j = tree.query(x, k=2)[1][:, 1]
        self.d = np.linalg.norm(x - x[self.j], axis=1)
        dbar = max(float(np.mean(self.d)), 1e-6)
        self.sigma = max(bandwidth_scale * dbar, 1e-6)
        self.mu = np.linspace(0.5 * dbar, 2.5 * dbar, bins)
        self.bins = bins
        self.H, self.dH_dd = self._histogram(self.d)

    def _histogram(self, d: np.ndarray):
        z = (d[:, None] - self.mu[None, :]) / self.sigma  # n x K
        kernels = np.exp(-0.5 * z ** 2)  # n x K per-point kernel weights
        r = kernels.sum(axis=0)  # K
        big_r = max(r.sum(), 1e-12)
        q = r / big_r
        safe_q = np.maximum(q, 1e-12)
        h = float(-(q * np.log(safe_q)).sum() / np.log(self.bins))
        s = -(np.log(safe_q) / np.log(self.bins) + h)  # K, dH/dq_k
        # dH/dd_i = (1/R) sum_k s_k K_ik * (-(d_i - mu_k)/sigma^2).
        # The q_k-normalization cross term vanishes because sum_k s_k q_k = 0.
        per_point = kernels * s[None, :] * (-(d[:, None] - self.mu[None, :]) / self.sigma ** 2)
        dH_dd = per_point.sum(axis=1) / big_r
        return h, dH_dd

    def value(self, x: np.ndarray) -> float:
        """H_d at candidate positions with frozen bins, bandwidth, and pairs."""
        d = np.linalg.norm(x - x[self.j], axis=1)
        z = (d[:, None] - self.mu[None, :]) / self.sigma
        r = np.exp(-0.5 * z ** 2).sum(axis=0)
        q = r / max(r.sum(), 1e-12)
        safe_q = np.maximum(q, 1e-12)
        return float(-(q * np.log(safe_q)).sum() / np.log(self.bins))

    def gradient(self, x: np.ndarray) -> np.ndarray:
        """Gradient of H_d at the construction positions (dH_dd frozen)."""
        d = np.maximum(np.linalg.norm(x - x[self.j], axis=1), 1e-12)
        u = (x - x[self.j]) / d[:, None]  # dd_i/dx_i
        grad = np.zeros_like(x)
        idx = np.arange(len(x))
        np.add.at(grad, idx, self.dH_dd[:, None] * u)
        np.add.at(grad, self.j, -self.dH_dd[:, None] * u)
        return grad


def _position_value(x, masses, bary, target_m, pair, lam_a, lam_e, edge_scales, entropy,
                    edge_weight_mode, structure, soft_ctx=None, lam_d=0.0, de=None):
    transport = np.sum(masses * np.sum((x - bary) ** 2, axis=1)) / (2.0 * target_m)
    aniso = pair.value(x) if lam_a != 0 else 0.0
    if lam_e != 0:
        if soft_ctx is not None:
            # Re-evaluate the differentiable entropy at this candidate x so the
            # line search sees the true positional dependence of the histogram.
            soft = SoftCellEntropy(soft_ctx["diagram"], x, soft_ctx["w"],
                                   soft_ctx["bins"], soft_ctx["temperature"])
            cell_h = soft.H
        else:
            cell_h = entropy
        a = bilinear(structure.gradient_magnitude, x)
        if not edge_weight_mode:
            a = np.full_like(a, np.mean(structure.gradient_magnitude))
        edge = np.sum(edge_scales * a * cell_h)
    else:
        edge = 0.0
    # De-regularizer: minimizing -H_d maximizes spacing diversity.
    dereg = lam_d * (-de.value(x)) if (lam_d != 0 and de is not None) else 0.0
    return transport + lam_a * aniso + lam_e * edge + dereg


def optimize_saot(rho: np.ndarray, config: Config, method: str = "full"):
    """Optimize a point set.

    method: 'wcs', 'bnot', 'aniso', 'entropy', 'full', 'fixed_edge',
            'dr' (BNOT + de-regularizer), 'dr_full' (all terms), or
            'manual' (Li-et-al-style comparison: the anisotropy field is a
            user-supplied constant direction instead of the structure tensor).
    """
    start_time = time.perf_counter()
    rng = np.random.default_rng(config.seed)
    diagram = RasterPowerDiagram(rho)
    structure = compute_structure(rho)
    if method == "manual":
        # User-supplied direction everywhere with full coherence: the anisotropic
        # term is identical, only the field is hand-drawn, which isolates the
        # "automatic perception" advantage of the structure tensor.
        structure = StructureField(
            theta=np.full_like(structure.theta, float(config.manual_angle)),
            coherence=np.ones_like(structure.coherence),
            gradient_magnitude=structure.gradient_magnitude,
            grad_g_x=structure.grad_g_x,
            grad_g_y=structure.grad_g_y,
        )
    n = config.n_points
    target_m = diagram.total_mass / n
    x = initial_points(rho, n, rng)
    w = np.zeros(n)
    history = []
    frames = []
    if config.record_frames:
        frames.append(x.copy())
    weight_evaluations = 0
    final_weight_iterations = 0

    lam_a = config.lambda_aniso if method in ("aniso", "full", "fixed_edge", "dr_full", "manual") else 0.0
    lam_e = config.lambda_edge if method in ("entropy", "full", "fixed_edge", "dr_full", "manual") else 0.0
    lam_d = config.lambda_dereg if method in ("dr", "dr_full") else 0.0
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
        if lam_e != 0 and config.soft_entropy:
            temperature = config.soft_temperature_scale * (diagram.total_mass / n)
            soft_ctx = {"diagram": diagram, "w": w, "bins": config.histogram_bins,
                        "temperature": temperature}
            soft0 = SoftCellEntropy(diagram, x, w, config.histogram_bins, temperature)
            entropy = soft0.H  # differentiable per-cell entropy at the current x
        else:
            soft_ctx = None
            soft0 = None
            entropy = cell_entropy(labels, diagram.flat_rho, n, config.histogram_bins)
        cap_rms = float(np.sqrt(np.mean(((masses - target_m) / target_m) ** 2)))
        history.append({"outer": outer, "transport": transport, "capacity_rms": cap_rms,
                        "elapsed": time.perf_counter() - start_time})
        if outer == config.n_outer:
            break

        de = None
        if lam_d != 0:
            de = DistanceEntropy(x, config.dereg_bins, config.dereg_bandwidth_scale)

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
            if soft0 is not None:
                # d/dx of sum_i edge_scales_i * a(x_i) * H_i(x).
                # The soft entropy contributes a genuine positional gradient
                # even in the fixed-edge ablation (where grad a == 0).
                if adaptive:
                    hgx = bilinear(structure.grad_g_x, x)
                    hgy = bilinear(structure.grad_g_y, x)
                    grad += lam_e * edge_scales[:, None] * entropy[:, None] * np.column_stack((hgx, hgy))
                    a_eff = bilinear(structure.gradient_magnitude, x)
                else:
                    a_eff = np.full(n, np.mean(structure.gradient_magnitude))
                grad += lam_e * soft0.gradient(x, edge_scales * a_eff)
            else:
                a_x = bilinear(structure.gradient_magnitude, x)
                if not adaptive:
                    a_x[:] = np.mean(structure.gradient_magnitude)
                    hgx = np.zeros(n)
                    hgy = np.zeros(n)
                else:
                    hgx = bilinear(structure.grad_g_x, x)
                    hgy = bilinear(structure.grad_g_y, x)
                grad += lam_e * edge_scales[:, None] * entropy[:, None] * np.column_stack((hgx, hgy))
        if lam_d != 0:
            grad += lam_d * (-de.gradient(x))

        value0 = _position_value(x, masses, bary, target_m, pair, lam_a, lam_e,
                                 edge_scales, entropy, adaptive, structure, soft_ctx,
                                 lam_d=lam_d, de=de)
        direction = -grad
        directional = float(np.sum(grad * direction))
        step = 1.0
        accepted = False
        for _ in range(14):
            trial = x + step * direction
            trial[:, 0] = np.clip(trial[:, 0], 0.05, rho.shape[1] - 0.05)
            trial[:, 1] = np.clip(trial[:, 1], 0.05, rho.shape[0] - 0.05)
            value1 = _position_value(trial, masses, bary, target_m, pair, lam_a, lam_e,
                                     edge_scales, entropy, adaptive, structure, soft_ctx,
                                     lam_d=lam_d, de=de)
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
        if config.record_frames:
            frames.append(x.copy())

    runtime = time.perf_counter() - start_time
    labels, d2, transport, masses, bary = diagram.assign(x, w)
    entropy = cell_entropy(labels, diagram.flat_rho, n, config.histogram_bins)
    nn_d = cKDTree(x).query(x, k=2)[0][:, 1]
    dbar = max(float(np.mean(nn_d)), 1e-6)
    nn_h = DistanceEntropy(x, config.dereg_bins, config.dereg_bandwidth_scale).H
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
        "nn_distance_entropy": float(nn_h),
        "cv_nn_distance_direct": float(np.std(nn_d) / dbar),
    }
    return {"points": x, "weights": w, "labels": labels.reshape(rho.shape),
            "masses": masses, "barycenters": bary, "structure": structure,
            "stats": stats, "history": history, "config": asdict(config),
            "frames": frames}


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
