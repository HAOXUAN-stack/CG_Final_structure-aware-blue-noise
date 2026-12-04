"""Eight-image grayscale benchmark: four synthetic and four scikit-image inputs.

Optionally extended with a BSDS500 subset (data/bsds/*.jpg) when present.
"""
from pathlib import Path
import numpy as np
from skimage import data, transform
import matplotlib.pyplot as plt
from PIL import Image


def make_images(size=80):
    yy, xx = np.mgrid[:size, :size].astype(float)
    u, v = xx / size, yy / size
    images = {}
    images["sharp_edge"] = np.where(xx < size * 0.48, 0.88, 0.22)
    images["diagonal_bands"] = np.where(((xx + yy) % (size / 3.2)) < size / 6.4, 0.82, 0.18)
    radius = np.hypot(xx - size * 0.52, yy - size * 0.48)
    images["concentric_rings"] = 0.50 + 0.43 * np.sin(radius * 0.50)
    images["directional_wave"] = 0.50 + 0.43 * np.sin((0.70 * xx + 0.35 * yy) * 0.43)
    images["directional_wave"] *= 0.70 + 0.30 * np.exp(-((u - 0.55) ** 2 + (v - 0.45) ** 2) / 0.20)

    def resize(im):
        return transform.resize(im, (size, size), anti_aliasing=True, preserve_range=True)

    images["camera"] = resize(data.camera())
    images["coins"] = resize(data.coins())
    images["moon"] = resize(data.moon())
    # Black lettering on a light background, rather than a predominantly dark field.
    images["text"] = 1.0 - resize(data.text())
    images.update(bsds_images(size))
    return {k: np.asarray(v, dtype=float) for k, v in images.items()}


BSDS_DIR = Path(__file__).resolve().parents[1] / "data" / "bsds"


def bsds_images(size=80, max_images=3):
    """Load a BSDS500 subset from data/bsds/*.jpg if the directory is populated.

    The official archive (BSR_bsds500.tgz, Berkeley) is downloaded once and the
    clearest-contour images are exported into data/bsds by select_bsds.py. When
    the subset is absent, this returns an empty dict so every experiment runs
    unchanged on the eight standard inputs.
    """
    images = {}
    if not BSDS_DIR.exists():
        return images
    jpgs = sorted(BSDS_DIR.glob("*.jpg"))[:max_images]
    for jpg in jpgs:
        gray = np.asarray(Image.open(jpg).convert("L"), dtype=float) / 255.0
        images[f"bsds_{jpg.stem}"] = transform.resize(gray, (size, size), anti_aliasing=True, preserve_range=True)
    return images


def save_images(images, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, image in images.items():
        np.save(out / f"{name}.npy", image)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2))
    for ax, (name, image) in zip(axes.ravel(), images.items()):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(name.replace("_", " ").title(), fontsize=11)
        ax.axis("off")
    fig.suptitle("Benchmark Inputs: Four Synthetic and Four Standard Test Images", fontsize=15, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out.parent / "figures" / "benchmark_inputs.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    save_images(make_images(), root / "data")
