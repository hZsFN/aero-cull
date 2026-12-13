"""FastRawViewer-equivalent Focus Peaking & aircraft sharpness analyzer.

Computes noise-normalized, contrast-balanced high-frequency peaking energy strictly
inside the segmented aircraft mask vs. background to detect AF miss, motion blur,
heat haze, and foreground/background misfocus.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class FocusMetrics:
    """Focus peaking and acutance measurements on an aircraft mask."""

    focus_score: float = 0.0  # Main calibrated sharpness score (~0..100+)
    exposed_focus_score: float = 0.0  # P98 exposed-structure focus score (resists wing-vapor veiling)
    interior_peak: float = 0.0  # P92 clean peaking energy inside eroded fuselage/wing interior
    full_mask_peak: float = 0.0  # P92 clean peaking energy across entire aircraft mask
    acutance_ratio: float = 1.0  # High-to-mid frequency sharpness ratio (contrast invariant)
    noise_floor: float = 0.0  # Estimated sky/smooth background sensor noise floor
    bg_peak: float = 0.0  # Top peaking energy in background outside aircraft
    fg_bg_ratio: float = 10.0  # focus_score / max(bg_peak, 1) — low value indicates misfocus to bg
    source_long_edge: int = 0  # Resolution long edge at which metrics were computed
    used_libraw: bool = False


def compute_aircraft_focus_peaking(
    image_bgr: np.ndarray,
    aircraft_mask: np.ndarray,
    used_libraw: bool = False,
) -> FocusMetrics:
    """Compute FRV-style focus peaking metrics on the segmented aircraft vs background."""
    h, w = image_bgr.shape[:2]
    long_edge = max(h, w)

    if aircraft_mask is None or aircraft_mask.size == 0:
        return FocusMetrics(source_long_edge=long_edge, used_libraw=used_libraw)

    # Compute bounding ROI in mask coordinates first so we NEVER allocate a 33MP full-frame mask!
    mh, mw = aircraft_mask.shape[:2]
    mask_bin_small = aircraft_mask > 127
    if int(np.count_nonzero(mask_bin_small)) < 16:
        return FocusMetrics(source_long_edge=long_edge, used_libraw=used_libraw)

    ys, xs = np.nonzero(mask_bin_small)
    scale_x = w / float(mw)
    scale_y = h / float(mh)
    pad = max(16, int(round(0.015 * long_edge)))
    y1 = max(0, int(round(int(ys.min()) * scale_y)) - pad)
    y2 = min(h, int(round((int(ys.max()) + 1) * scale_y)) + pad)
    x1 = max(0, int(round(int(xs.min()) * scale_x)) - pad)
    x2 = min(w, int(round((int(xs.max()) + 1) * scale_x)) + pad)

    roi_h = y2 - y1
    roi_w = x2 - x1
    if roi_h < 16 or roi_w < 16:
        return FocusMetrics(source_long_edge=long_edge, used_libraw=used_libraw)

    # Crop corresponding mask patch and resize ONLY the aircraft ROI mask to full image pixels
    sy1 = max(0, int(np.floor(y1 / scale_y)))
    sy2 = min(mh, int(np.ceil(y2 / scale_y)))
    sx1 = max(0, int(np.floor(x1 / scale_x)))
    sx2 = min(mw, int(np.ceil(x2 / scale_x)))
    mask_crop_small = aircraft_mask[sy1:sy2, sx1:sx2]
    if mask_crop_small.shape[:2] != (roi_h, roi_w):
        roi_mask = cv2.resize(mask_crop_small, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST) > 127
    else:
        roi_mask = mask_crop_small > 127

    if int(np.count_nonzero(roi_mask)) < 64:
        return FocusMetrics(source_long_edge=long_edge, used_libraw=used_libraw)

    roi_bgr = image_bgr[y1:y2, x1:x2]
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 1. Estimate sensor high-ISO noise floor from quietest patches outside aircraft
    noise_floor = _estimate_noise_floor(image_bgr, mask_bin_small)

    # 2. High-frequency focus peaking energy (Laplacian + Tenengrad)
    energy_raw, lap_abs = _peaking_energy_map(roi_gray)
    energy_clean = np.maximum(0.0, energy_raw - 2.2 * noise_floor)

    # 3. High-to-mid frequency acutance ratio (robust to low-contrast grey jets vs high-contrast liveries)
    # Blurring a tack-sharp aircraft drops pixel-scale energy sharply; blurring an already-soft aircraft barely changes it.
    roi_blur = cv2.GaussianBlur(roi_gray, (0, 0), sigmaX=1.35)
    energy_blur, _ = _peaking_energy_map(roi_blur)
    energy_blur_clean = np.maximum(0.0, energy_blur - 0.8 * noise_floor)

    # 4. Separate inner aircraft CONTOUR RING (matching FastRawViewer green outline!) from interior
    # Stay STRICTLY inside roi_mask (never dilate into background fences/trees!)
    ring_r = max(4, min(14, int(round(long_edge / 500))))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_r + 1, 2 * ring_r + 1))
    roi_mask_u8 = roi_mask.astype(np.uint8)
    eroded_mask = cv2.erode(roi_mask_u8, k_ring) > 0
    contour_mask = roi_mask & (~eroded_mask)
    if int(np.count_nonzero(contour_mask)) < 32:
        contour_mask = roi_mask

    tile_size = max(12, min(28, int(round(long_edge / 110))))
    contour_peak, contour_ratio, contour_p96 = _tile_peaking_stats(
        energy_clean, energy_blur_clean, contour_mask, tile_size, min_cov=0.12
    )
    full_peak, full_ratio, full_p98 = _tile_peaking_stats(
        energy_clean, energy_blur_clean, roi_mask, tile_size, min_cov=0.28
    )

    contour_acu_factor = float(np.clip((contour_ratio - 1.05) / 1.15, 0.25, 1.85))
    contour_focus = float(contour_peak * contour_acu_factor)

    if int(np.count_nonzero(eroded_mask)) >= max(100, tile_size * tile_size):
        interior_peak, interior_ratio, interior_p98 = _tile_peaking_stats(
            energy_clean, energy_blur_clean, eroded_mask, tile_size, min_cov=0.28
        )
        interior_acu_factor = float(np.clip((interior_ratio - 1.05) / 1.15, 0.25, 1.85))
        interior_focus = float(interior_peak * interior_acu_factor)
    else:
        interior_peak = full_peak
        interior_ratio = full_ratio
        interior_focus = contour_focus

    # Contour-first focus score ("一般机身轮廓对上了就是对上了"):
    # - Dark stealth jets / wing-vapor jets: crisp outer contour wins (0.90 * contour_focus)
    # - White airliners on bright clouds: crisp interior windows/lettering wins (0.80 * interior_focus)
    # - Truly out-of-focus shots: BOTH contour and interior are soft -> accurately low score
    focus_score = float(
        max(
            0.72 * contour_focus + 0.28 * interior_focus,
            0.90 * contour_focus,
            0.80 * interior_focus,
        )
    )

    acutance = float(0.70 * contour_ratio + 0.30 * interior_ratio)
    # Top-4% exposed contour focus (for heavy wing-vapor shots where only nose/wingtips/tailfins poke out)
    exposed_focus_score = float(contour_p96 * contour_acu_factor)

    # 5. Background peaking energy (sampled grid outside dilated aircraft mask) for misfocus detection
    bg_peak = _estimate_background_peak(image_bgr, mask_bin_small, noise_floor, tile_size)
    fg_bg_ratio = float(focus_score / max(bg_peak, 1.0))

    return FocusMetrics(
        focus_score=round(focus_score, 3),
        exposed_focus_score=round(exposed_focus_score, 3),
        interior_peak=round(float(interior_peak), 3),
        full_mask_peak=round(float(full_peak), 3),
        acutance_ratio=round(float(acutance), 3),
        noise_floor=round(float(noise_floor), 3),
        bg_peak=round(float(bg_peak), 3),
        fg_bg_ratio=round(fg_bg_ratio, 3),
        source_long_edge=long_edge,
        used_libraw=used_libraw,
    )


def _peaking_energy_map(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute FRV-like high-frequency edge & fine-detail response."""
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy) * 0.25
    energy = 0.60 * lap + 0.40 * grad
    return energy, lap


def _tile_peaking_stats(
    energy_clean: np.ndarray,
    energy_blur_clean: np.ndarray,
    mask: np.ndarray,
    tile_size: int,
    min_cov: float = 0.28,
) -> tuple[float, float, float]:
    """Vectorized C++ boxFilter local tile energy at P92 & P96 (~50x faster than Python loops)."""
    h, w = mask.shape
    k = max(9, min(tile_size, min(h, w)))
    if k < 9:
        vals = energy_clean[mask]
        b_vals = energy_blur_clean[mask]
        if vals.size == 0:
            return 0.0, 1.0, 0.0
        return (
            float(np.percentile(vals, 92)),
            float((np.mean(vals) + 0.5) / (np.mean(b_vals) + 0.5)),
            float(np.percentile(vals, 96)),
        )

    m_f = mask.astype(np.float32)
    mask_cov = cv2.boxFilter(m_f, ddepth=-1, ksize=(k, k), normalize=True, borderType=cv2.BORDER_CONSTANT)
    e_sum = cv2.boxFilter(
        energy_clean * m_f, ddepth=-1, ksize=(k, k), normalize=True, borderType=cv2.BORDER_CONSTANT
    )
    b_sum = cv2.boxFilter(
        energy_blur_clean * m_f, ddepth=-1, ksize=(k, k), normalize=True, borderType=cv2.BORDER_CONSTANT
    )

    # Sample at stride = k//2 to match overlapping tile grid while running entirely in vectorized C++/NumPy
    stride = max(4, k // 2)
    cov_s = mask_cov[::stride, ::stride]
    valid = cov_s >= min_cov
    if not np.any(valid):
        vals = energy_clean[mask]
        b_vals = energy_blur_clean[mask]
        if vals.size == 0:
            return 0.0, 1.0, 0.0
        return (
            float(np.percentile(vals, 92)),
            float((np.mean(vals) + 0.5) / (np.mean(b_vals) + 0.5)),
            float(np.percentile(vals, 96)),
        )

    e_means = e_sum[::stride, ::stride][valid] / cov_s[valid]
    b_means = b_sum[::stride, ::stride][valid] / cov_s[valid]

    peak = float(np.percentile(e_means, 92))
    p96 = float(np.percentile(e_means, 96))
    strong = e_means > 2.5
    if np.any(strong):
        ratios = (e_means[strong] + 0.5) / (b_means[strong] + 0.5)
        acutance = float(np.percentile(ratios, 85))
    else:
        acutance = 1.0
    return peak, acutance, p96


def _estimate_noise_floor(image_bgr: np.ndarray, aircraft_mask_small: np.ndarray) -> float:
    """Fast high-ISO noise floor estimation from quietest patches outside the aircraft."""
    h, w = image_bgr.shape[:2]
    mh, mw = aircraft_mask_small.shape[:2]
    patch = 64
    samples = []
    grid_y = np.linspace(0, max(0, h - patch), num=4, dtype=int)
    grid_x = np.linspace(0, max(0, w - patch), num=4, dtype=int)

    for y in grid_y:
        for x in grid_x:
            my1 = int(y * mh / h)
            my2 = max(my1 + 1, int((y + patch) * mh / h))
            mx1 = int(x * mw / w)
            mx2 = max(mx1 + 1, int((x + patch) * mw / w))
            if np.any(aircraft_mask_small[my1:my2, mx1:mx2]):
                continue
            crop = image_bgr[y : y + patch, x : x + patch]
            if crop.shape[0] < 16 or crop.shape[1] < 16:
                continue
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
            # Skip clipped white sky or dead black patches
            mean_v = float(np.mean(g))
            if mean_v < 8.0 or mean_v > 248.0:
                continue
            lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
            samples.append(float(np.median(lap)))

    if not samples:
        return 1.0
    # Take the quietest 25% of background patches (smooth sky) as sensor noise floor
    return float(np.clip(np.percentile(samples, 25), 0.5, 25.0))


def _estimate_background_peak(
    image_bgr: np.ndarray,
    aircraft_mask_small: np.ndarray,
    noise_floor: float,
    tile_size: int,
) -> float:
    """Sample background regions outside the aircraft to detect back/front-focus onto scenery."""
    h, w = image_bgr.shape[:2]
    mh, mw = aircraft_mask_small.shape[:2]
    patch = max(96, tile_size * 4)
    if h < patch or w < patch:
        return 0.0

    bg_peaks = []
    grid_y = np.linspace(0, h - patch, num=4, dtype=int)
    grid_x = np.linspace(0, w - patch, num=5, dtype=int)
    for y in grid_y:
        for x in grid_x:
            my1 = int(y * mh / h)
            my2 = max(my1 + 1, int((y + patch) * mh / h))
            mx1 = int(x * mw / w)
            mx2 = max(mx1 + 1, int((x + patch) * mw / w))
            if np.mean(aircraft_mask_small[my1:my2, mx1:mx2]) > 0.10:
                continue
            crop = image_bgr[y : y + patch, x : x + patch]
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
            energy_raw, _ = _peaking_energy_map(g)
            energy_clean = np.maximum(0.0, energy_raw - 2.2 * noise_floor)
            bg_peaks.append(float(np.percentile(energy_clean, 95)))

    if not bg_peaks:
        return 0.0
    return float(np.percentile(bg_peaks, 90))
