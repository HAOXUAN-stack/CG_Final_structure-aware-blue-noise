"""Export precomputed point sets for the interactive slider demo.

For each selected image we precompute:
  - the BNOT-Raster baseline,
  - an anisotropy-weight sweep (lambda_a in {0.02, 0.04, 0.08, 0.16}),
  - an entropy-weight sweep (lambda_e in {0.002, 0.01, 0.02}),
  - a de-regularizer sweep (lambda_d in {1, 2, 4, 8} -> set via --lam-grid).
The sliders in demo/index.html snap to these precomputed variants, so the
browser never has to run the solver.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import base64
import io
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from PIL import Image
from saot import Config, optimize_saot, normalize_density
from datasets import make_images

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
DEMO.mkdir(exist_ok=True)


def run_variant(task):
    image_name, variant, la, le, ld, soft = task
    rho = normalize_density(make_images()[image_name])
    cfg = Config(n_points=120, n_outer=16, weight_maxiter=60,
                 lambda_aniso=la, lambda_edge=le, lambda_dereg=ld,
                 aniso_strength=1.5, seed=0, soft_entropy=soft)
    if variant == "bnot":
        method = "bnot"
    elif ld > 0 and la > 0 and le > 0:
        method = "dr_full"
    elif ld > 0:
        method = "dr"
    else:
        method = "full"
    result = optimize_saot(rho, cfg, method)
    x = result["points"]
    st = result["structure"]
    # Sample structure fields at point locations (double-angle interpolation).
    from saot import bilinear
    z = bilinear(np.exp(2j * st.theta).real, x) + 1j * bilinear(np.exp(2j * st.theta).imag, x)
    theta_x = 0.5 * np.angle(z)
    coh_x = bilinear(st.coherence, x)
    return {
        "label": variant,
        "lambda_aniso": la, "lambda_edge": le, "lambda_dereg": ld,
        "points": [[round(float(px), 2), round(float(py), 2)] for px, py in x],
        "theta": [round(float(t), 3) for t in theta_x],
        "coherence": [round(float(c), 3) for c in coh_x],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", nargs="+", default=["sharp_edge", "diagonal_bands", "camera"])
    parser.add_argument("--soft", action="store_true")
    parser.add_argument("--lam-grid", nargs="+", type=float, default=[8.0, 16.0, 32.0, 64.0])
    args = parser.parse_args()
    images = make_images()
    for name in args.images:
        rho = normalize_density(images[name])
        tasks = [(name, "bnot", 0.0, 0.0, 0.0, False)]
        for la in [0.02, 0.04, 0.08, 0.16]:
            tasks.append((name, f"la={la}", la, 0.005, 0.0, args.soft))
        for le in [0.002, 0.01, 0.02]:
            tasks.append((name, f"le={le}", 0.04, le, 0.0, args.soft))
        for ld in args.lam_grid:
            tasks.append((name, f"ld={ld:g}", 0.04, 0.005, ld, args.soft))
        variants = []
        with ProcessPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(run_variant, t): t for t in tasks}
            for i, fut in enumerate(as_completed(futures), 1):
                variants.append(fut.result())
                print(f"[{name}] {i}/{len(tasks)} variants done", flush=True)
        # Grayscale image as PNG data URL (ink shown dark on white).
        img = images[name]
        pil = Image.fromarray((255 * np.clip(img, 0, 1)).astype(np.uint8))
        buf = io.BytesIO()
        pil.save(buf, format="PNG", optimize=True)
        payload = {
            "width": int(rho.shape[1]), "height": int(rho.shape[0]),
            "image_png": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
            "variants": variants,
        }
        out = DEMO / f"data_{name}.json"
        with open(out, "w") as f:
            json.dump(payload, f)
        print(f"Saved {out} ({out.stat().st_size // 1024} KB)", flush=True)
    # Bundle all JSONs into a JS file so index.html also works from file://
    # (browsers block fetch() of local JSON under file://).
    bundle = {}
    for path in DEMO.glob("data_*.json"):
        bundle[path.stem.replace("data_", "")] = json.loads(path.read_text(encoding="utf-8"))
    bundle_path = DEMO / "data_bundle.js"
    bundle_path.write_text(
        "window.DEMO_DATA = " + json.dumps(bundle, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8")
    print(f"Saved {bundle_path} ({bundle_path.stat().st_size // 1024} KB)", flush=True)


if __name__ == "__main__":
    main()
