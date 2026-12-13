"""Unit tests for airplane framing completeness and size checks."""

import numpy as np

from aero_cull.framing import analyze_framing


def test_centered_full_airplane_not_clipped():
    mask = np.zeros((400, 600), dtype=np.uint8)
    mask[150:250, 120:480] = 255  # 60% width span, well inside borders
    fm = analyze_framing((0.2, 0.375, 0.8, 0.625), mask)
    assert not fm.is_clipped()
    assert not fm.is_too_small()
    assert fm.span_ratio > 0.55


def test_nose_clipped_on_right_border():
    mask = np.zeros((400, 600), dtype=np.uint8)
    mask[160:240, 300:600] = 255  # touches right edge over 20% of height
    fm = analyze_framing((0.5, 0.4, 1.0, 0.6), mask)
    assert fm.is_clipped()
    assert "right" in fm.clipped_edges()
    assert "left" not in fm.clipped_edges()


def test_tiny_distant_aircraft_flagged_too_small():
    mask = np.zeros((1000, 1500), dtype=np.uint8)
    mask[490:510, 720:780] = 255  # 4% span
    fm = analyze_framing((720 / 1500, 490 / 1000, 780 / 1500, 510 / 1000), mask)
    assert fm.is_too_small(min_span_ratio=0.12, min_area_ratio=0.0035)


def test_sleek_thin_jet_with_wide_span_not_flagged_too_small():
    # Thin profile airliner/fighter: wide span (40%) but modest mask area (~1.5%)
    mask = np.zeros((1000, 1500), dtype=np.uint8)
    mask[480:520, 450:1050] = 255
    fm = analyze_framing((0.3, 0.48, 0.7, 0.52), mask)
    assert not fm.is_too_small(min_span_ratio=0.12, min_area_ratio=0.0035)
