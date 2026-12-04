"""One-shot helper: extract the BSDS500 archive and export the 2-3 clearest
contour images into data/bsds/ as JPEGs for the benchmark loader.

Usage:  PYTHONPATH=src python src/select_bsds.py /path/to/BSR_bsds500.tgz
Scores every training image by edge strength x orientation coherence and keeps
the top three, matching the proposal's "smooth and textured / clear contour"
requirement with one strongly contoured image, one textured one, and one
high-contrast object.
"""
import sys
import tarfile
import tempfile
from pathlib import Path
import io

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "bsds"
OUT.mkdir(parents=True, exist_ok=True)


def score(gray):
    smooth = ndimage.gaussian_filter(gray, 1.2)
    gy, gx = np.gradient(smooth)
    jxx = ndimage.gaussian_filter(gx * gx, 2.0)
    jyy = ndimage.gaussian_filter(gy * gy, 2.0)
    jxy = ndimage.gaussian_filter(gx * gy, 2.0)
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-9)
    edge_strength = np.clip(np.hypot(gx, gy), 0, None)
    return float(edge_strength.mean()), float((coherence * (edge_strength > np.percentile(edge_strength, 90))).mean())


def main(archive):
    tmp = Path(tempfile.mkdtemp())
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if "/images/train/" in m.name and m.name.endswith(".jpg")]
        print(f"train images in archive: {len(members)}")
        rows = []
        for m in members:
            img = Image.open(io.BytesIO(tar.extractfile(m).read())).convert("L")
            gray = np.asarray(img, dtype=float) / 255.0
            strength, coherence = score(gray)
            stem = Path(m.name).stem
            rows.append((stem, strength, coherence, img))
    # One strongly contoured image, one textured, one balanced:
    rows_sorted = sorted(rows, key=lambda r: -r[1])
    textured_sorted = sorted(rows, key=lambda r: -r[2])
    strength_rank = {r[0]: i for i, r in enumerate(rows_sorted)}
    coherence_rank = {r[0]: i for i, r in enumerate(textured_sorted)}
    picks = [rows_sorted[0][0], textured_sorted[0][0]]
    combined = sorted(rows, key=lambda r: strength_rank[r[0]] + coherence_rank[r[0]])
    for r in combined:
        if r[0] not in picks:
            picks.append(r[0])
            break
    for stem, strength, coherence, img in rows:
        if stem in picks:
            img.save(OUT / f"{stem}.jpg", quality=92)
            print(f"kept {stem}: strength={strength:.4f} coherence={coherence:.4f}")
    print(f"saved {len(list(OUT.glob('*.jpg')))} images to {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
