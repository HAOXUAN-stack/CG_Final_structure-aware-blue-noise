"""Convergence animation: random points -> W-step uniformization -> X-step
structure alignment. Renders a GIF with one frame per outer iteration."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from saot import Config, optimize_saot, normalize_density
from datasets import make_images

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"


def run_frames(image_name, method, soft, lam_dereg):
    rho = normalize_density(make_images()[image_name])
    cfg = Config(n_points=120, n_outer=16, weight_maxiter=60,
                 lambda_aniso=0.04, lambda_edge=0.005, lambda_dereg=lam_dereg,
                 aniso_strength=1.5, seed=0, soft_entropy=soft, record_frames=True)
    result = optimize_saot(rho, cfg, method)
    return rho, np.stack(result["frames"]), result["structure"]


def render(image_name, pairs, out_name, fps=2.5):
    """pairs: list of (label, rho, frames, structure)."""
    n_methods = len(pairs)
    n_frames = min(fr.shape[0] for _, _, fr, _ in pairs)
    fig, axes = plt.subplots(1, n_methods, figsize=(4.4 * n_methods, 4.7))
    if n_methods == 1:
        axes = [axes]
    plots = []
    for ax, (label, rho, frames, structure) in zip(axes, pairs):
        ax.imshow(1 - rho, cmap="gray", vmin=0, vmax=1, extent=(0, rho.shape[1], rho.shape[0], 0))
        scat = ax.scatter(frames[0][:, 0], frames[0][:, 1], s=14, c="#1A1E21", alpha=0.9, edgecolors="none")
        ax.set_xlim(0, rho.shape[1]); ax.set_ylim(rho.shape[0], 0)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(label, fontsize=13)
        plots.append((scat, frames))
    iteration_text = fig.text(0.5, 0.02, "", ha="center", fontsize=12)

    def update(k):
        for scat, frames in plots:
            scat.set_offsets(frames[k])
        stage = "initial" if k == 0 else ("outer iteration" if k < n_frames - 1 else "final")
        iteration_text.set_text(f"{stage} {k}/{n_frames - 1}")
        return [scat for scat, _ in plots] + [iteration_text]

    anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, blit=True)
    out = FIG / out_name
    anim.save(out, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", nargs="+", default=["sharp_edge", "diagonal_bands", "camera"])
    parser.add_argument("--soft", action="store_true")
    parser.add_argument("--lam-dereg", type=float, default=0.0)
    parser.add_argument("--fps", type=float, default=2.5)
    args = parser.parse_args()
    for name in args.images:
        rho_b, frames_b, struct_b = run_frames(name, "bnot", False, 0.0)
        rho_f, frames_f, struct_f = run_frames(name, "full", args.soft, 0.0)
        render(name, [("BNOT-Raster (isotropic)", rho_b, frames_b, struct_b),
                      ("SAOT-Full (structure-aware)", rho_f, frames_f, struct_f)],
               f"convergence_{name}.gif", fps=args.fps)


if __name__ == "__main__":
    main()
