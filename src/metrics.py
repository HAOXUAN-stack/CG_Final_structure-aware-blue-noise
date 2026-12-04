"""Reconstruction and spectral evaluation utilities."""
import numpy as np
from scipy import ndimage
from skimage.metrics import structural_similarity


def reconstruction_metrics(points, rho):
    h, w = rho.shape
    impulse = np.zeros((h, w), dtype=float)
    ij = np.floor(points).astype(int)
    ij[:, 0] = np.clip(ij[:, 0], 0, w - 1)
    ij[:, 1] = np.clip(ij[:, 1], 0, h - 1)
    np.add.at(impulse, (ij[:, 1], ij[:, 0]), 1.0)
    sigma = max(h, w) / (4.0 * np.sqrt(len(points)))
    recon = ndimage.gaussian_filter(impulse, sigma=sigma, mode="constant")
    recon *= rho.sum() / max(recon.sum(), 1e-12)
    rmse = float(np.sqrt(np.mean((recon - rho) ** 2)) / max(np.ptp(rho), 1e-12))
    ssim = float(structural_similarity(rho, recon, data_range=max(np.ptp(rho), 1e-12)))
    return {"reconstruction_rmse": rmse, "reconstruction_ssim": ssim,
            "reconstruction_sigma_pixels": float(sigma)}


def point_periodogram(points, domain_shape, raster=256):
    h, w = domain_shape
    im = np.zeros((raster, raster), dtype=float)
    ij = np.floor(points / np.array([w, h]) * raster).astype(int)
    ij = np.clip(ij, 0, raster - 1)
    np.add.at(im, (ij[:, 1], ij[:, 0]), 1.0)
    window = np.outer(np.hanning(raster), np.hanning(raster))
    centered = (im - im.mean()) * window
    power = np.abs(np.fft.fftshift(np.fft.fft2(centered))) ** 2
    power[raster // 2, raster // 2] = 0.0
    return power


def radial_spectrum(power):
    n = power.shape[0]
    yy, xx = np.mgrid[:n, :n]
    radius = np.hypot(xx - n // 2, yy - n // 2)
    rbins = np.arange(0, n // 2 + 1)
    ring = np.digitize(radius.ravel(), rbins) - 1
    sums = np.bincount(ring, weights=power.ravel(), minlength=len(rbins))
    counts = np.bincount(ring, minlength=len(rbins))
    mean = sums[:len(rbins)] / np.maximum(counts[:len(rbins)], 1)
    variance = np.bincount(ring, weights=(power.ravel() - mean[ring]) ** 2,
                           minlength=len(rbins)) / np.maximum(counts[:len(rbins)], 1)
    anisotropy = np.sqrt(np.maximum(variance[:len(rbins)], 0)) / np.maximum(mean[:len(rbins)], 1e-12)
    high = (rbins >= 0.30 * n) & (rbins <= 0.48 * n)
    norm = np.mean(mean[high]) if np.any(high) else np.mean(mean[1:])
    return rbins, mean / max(norm, 1e-12), anisotropy
