"""Aviation framing completeness analysis: border-clipping (nose/tail/wingtip) & subject scale."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class FramingMetrics:
    """Geometric framing properties of the primary airplane."""

    span_ratio: float = 0.0  # max(bbox_w/W, bbox_h/H)
    area_ratio: float = 0.0  # mask_pixels / (W * H)
    center_x: float = 0.5
    center_y: float = 0.5
    edge_contact_left: float = 0.0
    edge_contact_right: float = 0.0
    edge_contact_top: float = 0.0
    edge_contact_bottom: float = 0.0

    def clipped_edges(self, min_contact_ratio: float = 0.015) -> List[str]:
        edges: List[str] = []
        if self.edge_contact_left >= min_contact_ratio:
            edges.append("left")
        if self.edge_contact_right >= min_contact_ratio:
            edges.append("right")
        if self.edge_contact_top >= min_contact_ratio:
            edges.append("top")
        if self.edge_contact_bottom >= min_contact_ratio:
            edges.append("bottom")
        return edges

    def is_clipped(self, min_contact_ratio: float = 0.015) -> bool:
        return len(self.clipped_edges(min_contact_ratio)) > 0

    def is_too_small(self, min_span_ratio: float = 0.12, min_area_ratio: float = 0.0035) -> bool:
        # Both span AND mask area must be small to flag too-small, OR span drastically below threshold
        if self.span_ratio < min_span_ratio * 0.7:
            return True
        return self.span_ratio < min_span_ratio and self.area_ratio < min_area_ratio


def analyze_framing(
    bbox_norm: Tuple[float, float, float, float],
    mask: Optional[np.ndarray],
    border_margin: float = 0.008,
) -> FramingMetrics:
    """Compute subject scale, position, and border contact lengths from airplane mask."""
    x1, y1, x2, y2 = bbox_norm
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    span_ratio = max(bw, bh)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    if mask is None or mask.size == 0:
        return FramingMetrics(
            span_ratio=span_ratio,
            area_ratio=bw * bh * 0.4,
            center_x=cx,
            center_y=cy,
            edge_contact_left=bh if x1 <= border_margin else 0.0,
            edge_contact_right=bh if x2 >= (1.0 - border_margin) else 0.0,
            edge_contact_top=bw if y1 <= border_margin else 0.0,
            edge_contact_bottom=bw if y2 >= (1.0 - border_margin) else 0.0,
        )

    h, w = mask.shape[:2]
    binary = mask > 0
    area_ratio = float(np.count_nonzero(binary)) / float(max(h * w, 1))

    # Measure contact along each border band (e.g. outer 0.8% pixels)
    mx = max(2, int(round(w * border_margin)))
    my = max(2, int(round(h * border_margin)))

    # Project mask onto each border to measure continuous/total contact fraction of that border length
    left_band = np.any(binary[:, :mx], axis=1)
    right_band = np.any(binary[:, w - mx :], axis=1)
    top_band = np.any(binary[:my, :], axis=0)
    bottom_band = np.any(binary[h - my :, :], axis=0)

    return FramingMetrics(
        span_ratio=span_ratio,
        area_ratio=area_ratio,
        center_x=cx,
        center_y=cy,
        edge_contact_left=float(np.count_nonzero(left_band)) / float(max(h, 1)),
        edge_contact_right=float(np.count_nonzero(right_band)) / float(max(h, 1)),
        edge_contact_top=float(np.count_nonzero(top_band)) / float(max(w, 1)),
        edge_contact_bottom=float(np.count_nonzero(bottom_band)) / float(max(w, 1)),
    )
