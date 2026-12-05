"""Generate publication-style figures and statistical tables from saved raw runs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy import stats
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
COLORS = {"wcs": "#8A9399", "bnot": "#315C72", "aniso": "#3D7A68",
          "entropy": "#A0713D", "full": "#8B4E5B", "fixed_edge": "#78658A",
          "dr": "#5B8C5A", "dr_full": "#C75B39", "random": "#A1A1A1"}
LABELS = {"wcs": "WCS", "bnot": "BNOT-Raster", "aniso": "SAOT-A",
          "entropy": "SAOT-E", "full": "SAOT-Full", "fixed_edge": "SAOT-FixedEdge",
          "dr": "SAOT-DR", "dr_full": "SAOT-DR-Full", "random": "Random"}
METHODS = ["wcs", "bnot", "aniso", "entropy", "full", "fixed_edge", "dr", "dr_full"]


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_run(image, method, seed=1):
    return np.load(RES / "points" / f"{image}_{method}_s{seed}.npz")


def draw_points(ax, points, strokes=False, theta=None, coherence=None):
    ax.set_facecolor("white")
    if strokes:
        nn = cKDTree(points).query(points, k=2)[0][:, 1]
        base = np.median(nn)
        coh = np.clip(coherence, 0, 1)
        lengths = base * (0.45 + 0.75 * coh)
        vec = np.column_stack((np.cos(theta), np.sin(theta)))
        segments = np.stack((points - 0.5 * lengths[:, None] * vec,
                             points + 0.5 * lengths[:, None] * vec), axis=1)
        ax.add_collection(LineCollection(segments, colors="#202426", linewidths=0.65, alpha=0.82))
    else:
        ax.scatter(points[:, 0], points[:, 1], s=8, c="#202426", alpha=0.80, edgecolors="none")


def qualitative_figures():
    selected = ["sharp_edge", "diagonal_bands", "camera", "moon"]
    fig, axes = plt.subplots(len(selected), 4, figsize=(12, 12.4))
    for r, name in enumerate(selected):
        b = load_run(name, "bnot")
        f = load_run(name, "full")
        rho = b["rho"]
        axes[r, 0].imshow(1 - rho, cmap="gray", vmin=0, vmax=1)
        draw_points(axes[r, 1], b["points"])
        draw_points(axes[r, 2], f["points"])
        p = f["points"]
        ij = np.clip(np.floor(p).astype(int), 0, rho.shape[0] - 1)
        coh = f["coherence"][ij[:, 1], ij[:, 0]]
        th = f["theta"][ij[:, 1], ij[:, 0]]
        draw_points(axes[r, 3], p, True, th, coh)
        for c in range(4):
            ax = axes[r, c]
            ax.set_xlim(0, rho.shape[1]); ax.set_ylim(rho.shape[0], 0)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            if c > 0:
                ax.set_facecolor("white")
            if r == 0:
                ax.set_title(["Density input", "BNOT-Raster points", "SAOT-Full points",
                              "SAOT coherence strokes"][c], fontsize=12)
        axes[r, 0].set_ylabel(name.replace("_", " ").title(), fontsize=11)
    fig.suptitle("Structure-aware sampling changes local organization while retaining image density", fontsize=16, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    save(fig, "qualitative_montage.png")

    # Detailed edge crop with power-cell assignments.
    name = "sharp_edge"
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    b = load_run(name, "bnot"); f = load_run(name, "full")
    rho = b["rho"]
    axes[0].imshow(1 - rho, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Input: vertical high-contrast edge")
    for ax, dat, title in zip(axes[1:], [b, f], ["BNOT-Raster cells", "SAOT-Full cells"]):
        ax.imshow(dat["labels"], cmap="tab20", interpolation="nearest", alpha=0.75)
        ax.scatter(dat["points"][:, 0], dat["points"][:, 1], s=12, c="black")
        ax.set_title(title)
    for ax in axes:
        ax.set_xlim(26, 54); ax.set_ylim(68, 12); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Magnified power cells expose behavior around the edge", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "edge_power_cells.png")


def statistical_tables(df):
    metrics = ["capacity_rms_percent", "capacity_max_percent", "transport_per_mass",
               "normalized_min_distance", "alignment_error_degrees", "reconstruction_ssim",
               "reconstruction_rmse", "runtime_seconds", "mean_cell_entropy"]
    grouped = df.groupby("method")[metrics].agg(["mean", "std"])
    grouped.to_csv(RES / "method_summary.csv")
    image_method = df.groupby(["image", "method"])[metrics].mean().reset_index()
    image_method.to_csv(RES / "image_method_summary.csv", index=False)

    def paired_table(method_b):
        rows = []
        wide = image_method.pivot(index="image", columns="method")
        for metric in metrics:
            a = wide[metric]["bnot"].values
            b = wide[metric][method_b].values
            diff = b - a
            n = len(diff)
            mean = diff.mean()
            se = stats.tstd(diff) / np.sqrt(n)
            ci = stats.t.ppf(0.975, n - 1) * se
            ttest = stats.ttest_rel(b, a)
            try:
                wilcoxon = stats.wilcoxon(b, a).pvalue
            except ValueError:
                wilcoxon = np.nan
            rows.append({"metric": metric, "bnot_mean": a.mean(), "full_mean": b.mean(),
                         "paired_difference": mean,
                         "relative_change_percent": 100 * mean / a.mean() if abs(a.mean()) > 1e-12 else np.nan,
                         "ci95_low": mean - ci, "ci95_high": mean + ci,
                         "paired_t_pvalue": ttest.pvalue, "wilcoxon_pvalue": wilcoxon,
                         "images_compared": n})
        return pd.DataFrame(rows)

    paired = paired_table("full")
    paired.to_csv(RES / "paired_full_vs_bnot.csv", index=False)
    if "dr_full" in df.method.unique():
        paired_table("dr_full").to_csv(RES / "paired_drfull_vs_bnot.csv", index=False)
    return image_method, paired


def quantitative_figures(df, image_method, paired):
    # Alignment by input.
    order = list(dict.fromkeys(df.sort_values("image")["image"]))
    fig, ax = plt.subplots(figsize=(12, 5.3))
    x = np.arange(len(order)); width = 0.25
    for k, method in enumerate(["bnot", "aniso", "full"]):
        sub = image_method[image_method.method == method].set_index("image").loc[order]
        ax.bar(x + (k - 1) * width, sub["alignment_error_degrees"], width,
               label=LABELS[method], color=COLORS[method])
    ax.set_xticks(x); ax.set_xticklabels([s.replace("_", "\n") for s in order], fontsize=9)
    ax.set_ylabel("Coherence-weighted angle error (degrees; lower is better)")
    ax.legend(frameon=False, ncol=3)
    ax.grid(axis="y", alpha=0.2)
    delta = paired.loc[paired.metric == "alignment_error_degrees", "relative_change_percent"].iloc[0]
    ax.set_title(f"SAOT-Full changes mean structure-alignment error by {delta:+.1f}% versus BNOT-Raster")
    fig.tight_layout(); save(fig, "alignment_by_image.png")

    # Four-metric ablation comparison normalized to BNOT.
    metrics = ["alignment_error_degrees", "transport_per_mass", "normalized_min_distance", "reconstruction_ssim"]
    names = ["Alignment error", "Transport / mass", "Normalized min. distance", "Reconstruction SSIM"]
    means = df.groupby("method")[metrics].mean()
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.3))
    show = ["aniso", "entropy", "full", "fixed_edge", "dr_full"]
    ticklabels = ["A", "E", "Full", "Fixed", "DR-F"]
    for ax, metric, name in zip(axes, metrics, names):
        base = means.loc["bnot", metric]
        vals = [100 * (means.loc[m, metric] - base) / base for m in show]
        bars = ax.bar(range(len(show)), vals, color=[COLORS[m] for m in show])
        ax.axhline(0, color="#444444", lw=0.8)
        ax.set_xticks(range(len(show))); ax.set_xticklabels(ticklabels, fontsize=9)
        ax.set_title(name, fontsize=11)
        ax.set_ylabel("Change vs BNOT-Raster (%)")
        for bar, val in zip(bars, vals):
            label = f"{val:+.2f}" if abs(val) < 0.1 else f"{val:+.1f}"
            ax.text(bar.get_x() + bar.get_width()/2, val, label, ha="center",
                    va="bottom" if val >= 0 else "top", fontsize=8)
        ax.grid(axis="y", alpha=0.18)
    fig.suptitle("Ablation reveals which terms help and which impose a quality trade-off", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, "ablation_summary.png")

    # Per-image paired trade-off arrows.
    piv = image_method.pivot(index="image", columns="method")
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    for name in piv.index:
        x0 = piv.loc[name, ("transport_per_mass", "bnot")]
        y0 = piv.loc[name, ("alignment_error_degrees", "bnot")]
        x1 = piv.loc[name, ("transport_per_mass", "full")]
        y1 = piv.loc[name, ("alignment_error_degrees", "full")]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color="#8B4E5B", lw=1.3, alpha=0.8))
        ax.scatter(x0, y0, color=COLORS["bnot"], s=45, zorder=3)
        ax.scatter(x1, y1, color=COLORS["full"], s=45, zorder=3)
        ax.text(x1, y1, name.replace("_", " "), fontsize=8, va="center")
    ax.set_xlabel("L2 transport cost per unit ink mass (pixels²)")
    ax.set_ylabel("Structure-alignment error (degrees)")
    ax.grid(alpha=0.2)
    ax.set_title("Each arrow maps an input from BNOT-Raster to SAOT-Full")
    fig.tight_layout(); save(fig, "paired_tradeoff.png")

    # Capacity and reconstruction distributions.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, metric, ylabel in zip(axes, ["capacity_rms_percent", "reconstruction_ssim"],
                                  ["Capacity RMS error (%)", "Gaussian-reconstruction SSIM"]):
        data = [df.loc[df.method == m, metric].values for m in METHODS]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False,
                        medianprops={"color": "#222222", "lw": 1.2})
        for patch, m in zip(bp["boxes"], METHODS):
            patch.set_facecolor(COLORS[m]); patch.set_alpha(0.75)
        ax.set_xticks(range(1, len(METHODS)+1))
        ax.set_xticklabels([LABELS[m].replace("SAOT-", "") for m in METHODS], rotation=20)
        ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=0.2)
    axes[0].set_title("Weighted methods keep raster capacity residuals small")
    axes[1].set_title("Density reconstruction remains comparable across regularizers")
    fig.tight_layout(); save(fig, "capacity_and_reconstruction.png")

    # Convergence histories.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for method in ["bnot", "full"]:
        with open(RES / "points" / f"sharp_edge_{method}_s1_history.json") as f:
            hist = json.load(f)
        it = [h["outer"] for h in hist]
        transport = np.array([h["transport"] for h in hist])
        # Recover total mass from the saved density for normalization.
        rho = load_run("sharp_edge", method)["rho"]
        axes[0].plot(it, transport / rho.sum(), marker="o", ms=3, label=LABELS[method], color=COLORS[method])
        axes[1].plot(it, 100 * np.array([h["capacity_rms"] for h in hist]), marker="o", ms=3,
                     label=LABELS[method], color=COLORS[method])
    axes[0].set_ylabel("Transport cost / mass (pixels²)"); axes[0].set_xlabel("Outer iteration")
    axes[1].set_ylabel("Capacity RMS error (%)"); axes[1].set_xlabel("Outer iteration")
    axes[1].set_yscale("log")
    for ax in axes: ax.grid(alpha=0.2); ax.legend(frameon=False)
    axes[0].set_title("Transport convergence")
    axes[1].set_title("Capacity residuals fluctuate at pixel precision")
    fig.suptitle("Convergence traces on the sharp-edge input (seed 1)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, "convergence.png")

    # Runtime.
    runtime = df.groupby("method")["runtime_seconds"].agg(["mean", "std"]).loc[METHODS]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(range(len(METHODS)), runtime["mean"], yerr=runtime["std"], capsize=3,
           color=[COLORS[m] for m in METHODS])
    ax.set_xticks(range(len(METHODS))); ax.set_xticklabels([LABELS[m] for m in METHODS], rotation=18)
    ax.set_ylabel("Runtime per run (seconds)")
    ax.set_title("Regularization adds little cost beyond repeated weight solves")
    ax.grid(axis="y", alpha=0.2); fig.tight_layout(); save(fig, "runtime.png")


def uniform_figures(df):
    methods = ["random", "bnot", "dr", "dr_full"]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.5))
    for j, method in enumerate(methods):
        runs = [np.load(RES / "uniform" / f"uniform_{method}_s{s}.npz") for s in range(5)]
        freq = runs[0]["frequency"]
        radial = np.mean([r["radial"] for r in runs], axis=0)
        aniso = np.mean([r["anisotropy"] for r in runs], axis=0)
        power = np.mean([r["power"] for r in runs], axis=0)
        ax = axes[0, j]
        im = ax.imshow(np.log1p(power), cmap="magma", origin="lower")
        ax.set_title(f"{LABELS[method]} mean periodogram")
        ax.set_xticks([]); ax.set_yticks([])
        ax2 = axes[1, j]
        mask = freq <= 64
        ax2.plot(freq[mask], radial[mask], color=COLORS[method], lw=1.8)
        ax2.set_xlabel("Radial frequency (cycles / image)")
        if j == 0:
            ax2.set_ylabel("Normalized radial power")
        ax2.set_ylim(bottom=0); ax2.grid(alpha=0.2)
        ax2.set_title("Five-seed radial spectrum")
    fig.suptitle("Constant-density spectra: the de-regularizer fights lattice order without a full periodic solver", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, "uniform_spectra.png")

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.8))
    for ax, method in zip(axes, methods):
        run = np.load(RES / "uniform" / f"uniform_{method}_s1.npz")
        ax.scatter(run["points"][:, 0], run["points"][:, 1], s=5, c=COLORS[method])
        ax.set_xlim(0, 96); ax.set_ylim(0, 96); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        row = df[(df.method == method) & (df.seed == 1)].iloc[0]
        ax.set_title(f"{LABELS[method]}\nNorm. min. dist = {row.normalized_min_distance:.3f}")
    fig.suptitle("Uniform point distributions (256 points, seed 1)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.86)); save(fig, "uniform_point_sets.png")


def sensitivity_figures(suffix=""):
    path = RES / f"sweep_metrics{suffix}.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    metrics = [("alignment_error_degrees", "Alignment error (degrees)"),
               ("transport_per_mass", "Transport / mass (pixels²)"),
               ("normalized_min_distance", "Normalized minimum distance")]
    for sweep, xlabel in [("anisotropy", "Anisotropy weight λa"),
                          ("entropy", "Entropy weight λe"),
                          ("dereg", "De-regularization weight λd")]:
        sub = df[df.sweep_type == sweep]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        for ax, (metric, ylabel) in zip(axes, metrics):
            for image in sorted(sub.image.unique()):
                ss = sub[sub.image == image].groupby("parameter_value")[metric].mean()
                ax.plot(ss.index, ss.values, marker="o", ms=3, lw=1, alpha=0.5,
                        label=image.replace("_", " "))
            mean = sub.groupby("parameter_value")[metric].mean()
            ax.plot(mean.index, mean.values, marker="o", ms=6, lw=2.4,
                    color="#202426", label="Three-image mean")
            ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.grid(alpha=0.2)
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"{sweep.title()} sensitivity exposes a trade-off rather than a universally optimal weight", fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.91))
        save(fig, f"{sweep}_sensitivity.png")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", default="",
                        help="suffix of the metrics CSVs to read (e.g. '_soft')")
    args = parser.parse_args()
    df = pd.read_csv(RES / f"main_metrics{args.suffix}.csv")
    uniform = pd.read_csv(RES / f"uniform_metrics{args.suffix}.csv")
    image_method, paired = statistical_tables(df)
    qualitative_figures()
    quantitative_figures(df, image_method, paired)
    uniform_figures(uniform)
    sensitivity_figures(args.suffix)
    triple_comparison()
    print("Generated figures and statistical tables")


def triple_comparison(images=("sharp_edge", "diagonal_bands", "camera"), seed=0):
    """Three-way comparison: isotropic BNOT vs our automatic structure field vs
    a hand-drawn constant direction (Li-et-al-style manual input)."""
    def load(name, method):
        path = RES / "points" / f"{name}_{method}_s{seed}.npz"
        return np.load(path) if path.exists() else None

    rows = []
    for name in images:
        b = load(name, "bnot"); f = load(name, "full"); m = load(name, "manual")
        if b is not None and f is not None and m is not None:
            rows.append((name, b, f, m))
    if not rows:
        print("triple_comparison: extra variants not found, skipped")
        return
    fig, axes = plt.subplots(len(rows), 3, figsize=(12.6, 4.2 * len(rows)))
    if len(rows) == 1:
        axes = axes[None, :]
    for r, (name, b, f, m) in enumerate(rows):
        rho = b["rho"]
        for c, (dat, title) in enumerate([
                (b, "BNOT-Raster (isotropic)"),
                (f, "SAOT-Full (structure tensor, automatic)"),
                (m, "Manual direction field (45 deg, hand-drawn)")]):
            ax = axes[r, c]
            ax.imshow(1 - rho, cmap="gray", vmin=0, vmax=1, extent=(0, rho.shape[1], rho.shape[0], 0))
            ax.scatter(dat["points"][:, 0], dat["points"][:, 1], s=13, c="#1A1E21", alpha=0.9, edgecolors="none")
            # Short oriented strokes colored by coherence of the field actually used.
            p = dat["points"]
            coh = dat["coherence"]
            th = dat["theta"]
            ij = np.clip(np.floor(p).astype(int), 0, rho.shape[0] - 1)
            coh_p = coh[ij[:, 1], ij[:, 0]]
            th_p = th[ij[:, 1], ij[:, 0]]
            strong = coh_p > 0.25
            vec = np.column_stack((np.cos(th_p), np.sin(th_p)))
            base = np.median(cKDTree(p).query(p, k=2)[0][:, 1])
            lengths = np.full(len(p), base * 0.7)
            seg = np.stack((p - 0.5 * lengths[:, None] * vec, p + 0.5 * lengths[:, None] * vec), axis=1)
            lc = LineCollection(seg[strong], colors="#B34700", linewidths=0.9, alpha=0.75)
            ax.add_collection(lc)
            ax.set_xlim(0, rho.shape[1]); ax.set_ylim(rho.shape[0], 0)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=11.5)
        axes[r, 0].set_ylabel(name.replace("_", " ").title(), fontsize=11)
    fig.suptitle("Automatic structure perception vs hand-drawn direction fields (orange strokes = coherent regions)",
                 fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "triple_comparison.png")


if __name__ == "__main__":
    main()
