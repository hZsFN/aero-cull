"""Unit tests for FRV-equivalent focus peaking on sharp, blurred, noisy, and misfocused frames."""

import cv2
import numpy as np

from aero_cull.focus_peaking import compute_aircraft_focus_peaking


def _make_synthetic_plane_scene(blur_sigma: float = 0.0, noise_std: float = 0.0, sharp_bg: bool = False):
    h, w = 600, 900
    img = np.full((h, w, 3), (220, 190, 160), dtype=np.uint8)  # clean sky

    if sharp_bg:
        # High-frequency fence/trees background across the image
        for x in range(0, w, 6):
            cv2.line(img, (x, 0), (x, h), (40, 60, 40), 1)
        for y in range(0, h, 8):
            cv2.line(img, (0, y), (w, y), (30, 50, 30), 1)

    mask = np.zeros((h, w), dtype=np.uint8)
    plane_layer = img.copy()

    # Draw crisp airliner fuselage with cockpit windows, livery lettering, and wing details
    cv2.rectangle(plane_layer, (200, 250), (700, 340), (240, 240, 245), -1)
    cv2.rectangle(mask, (200, 250), (700, 340), 255, -1)
    # Cockpit & cabin windows (fine high-frequency detail)
    for wx in range(230, 660, 16):
        cv2.rectangle(plane_layer, (wx, 275), (wx + 7, 290), (25, 30, 40), -1)
    cv2.putText(
        plane_layer,
        "AIRBUS A350",
        (290, 325),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (160, 20, 20),
        2,
        cv2.LINE_AA,
    )

    if blur_sigma > 0:
        plane_layer = cv2.GaussianBlur(plane_layer, (0, 0), sigmaX=blur_sigma)
        # Optically realistic defocus blurs the aircraft silhouette edge into the sky/background too
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigmaX=blur_sigma)[..., None]
        img = np.clip(plane_layer.astype(np.float32) * alpha + img.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    else:
        m_bool = mask > 0
        img[m_bool] = plane_layer[m_bool]

    if noise_std > 0:
        rng = np.random.default_rng(42)
        noise = rng.normal(0, noise_std, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img, mask


def test_sharp_plane_beats_blurred_plane_decisively():
    sharp_img, mask = _make_synthetic_plane_scene(blur_sigma=0.0)
    soft_img, _ = _make_synthetic_plane_scene(blur_sigma=1.5)
    blurry_img, _ = _make_synthetic_plane_scene(blur_sigma=4.5)

    m_sharp = compute_aircraft_focus_peaking(sharp_img, mask)
    m_soft = compute_aircraft_focus_peaking(soft_img, mask)
    m_blurry = compute_aircraft_focus_peaking(blurry_img, mask)

    assert m_sharp.focus_score > m_soft.focus_score * 2.0
    assert m_soft.focus_score > m_blurry.focus_score * 1.5
    assert m_sharp.acutance_ratio > m_blurry.acutance_ratio


def test_high_iso_noise_does_not_turn_blurry_plane_sharp():
    sharp_img, mask = _make_synthetic_plane_scene(blur_sigma=0.0, noise_std=2.0)
    noisy_blur_img, _ = _make_synthetic_plane_scene(blur_sigma=4.5, noise_std=14.0)

    m_sharp = compute_aircraft_focus_peaking(sharp_img, mask)
    m_noisy_blur = compute_aircraft_focus_peaking(noisy_blur_img, mask)

    assert m_noisy_blur.noise_floor > m_sharp.noise_floor
    assert m_sharp.focus_score > m_noisy_blur.focus_score * 2.0


def test_detects_misfocus_onto_sharp_background():
    img, mask = _make_synthetic_plane_scene(blur_sigma=4.0, sharp_bg=True)
    m = compute_aircraft_focus_peaking(img, mask)
    assert m.bg_peak > 40.0
    assert m.fg_bg_ratio < 0.35


def test_matte_dark_stealth_jet_with_sharp_contour_scores_sharp():
    """Verify contour-first focus: a uniform dark stealth jet with crisp silhouette beats a blurred one."""
    h, w = 600, 900
    sharp_img = np.full((h, w, 3), (170, 170, 175), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array([[220, 300], [460, 250], [660, 210], [620, 300], [660, 390], [460, 350]], dtype=np.int32)
    cv2.fillPoly(sharp_img, [pts], (45, 48, 52))  # completely smooth matte dark fuselage interior!
    cv2.fillPoly(mask, [pts], 255)

    blur_img = cv2.GaussianBlur(sharp_img, (0, 0), sigmaX=3.5)
    m_sharp = compute_aircraft_focus_peaking(sharp_img, mask)
    m_blur = compute_aircraft_focus_peaking(blur_img, mask)
    assert m_sharp.focus_score > m_blur.focus_score * 2.5
    assert m_sharp.focus_score > 18.0
