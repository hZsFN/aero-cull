"""High-speed aviation burst grouping using EXIF millisecond timestamps & scale continuity."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List

from .cache import PhotoFeatures


@dataclass
class BurstGroup:
    burst_id: int
    folder: str
    members: List[PhotoFeatures]


def group_bursts(
    photos: List[PhotoFeatures],
    burst_gap_sec: float = 1.5,
) -> List[BurstGroup]:
    """Partition photos within each folder into temporal/visual burst sequences."""
    by_folder: Dict[str, List[PhotoFeatures]] = defaultdict(list)
    for p in photos:
        by_folder[p.folder].append(p)

    gap_ms = int(round(max(0.1, burst_gap_sec) * 1000.0))
    groups: List[BurstGroup] = []
    next_id = 1

    for folder in sorted(by_folder.keys()):
        items = sorted(
            by_folder[folder],
            key=lambda x: (
                x.timestamp_ms if x.timestamp_ms is not None else -1,
                x.filename.lower(),
            ),
        )
        current: List[PhotoFeatures] = []
        for item in items:
            if not current:
                current = [item]
                continue

            prev = current[-1]
            same_burst = _belongs_to_same_burst(prev, item, gap_ms)
            if same_burst:
                current.append(item)
            else:
                groups.append(BurstGroup(burst_id=next_id, folder=folder, members=current))
                next_id += 1
                current = [item]

        if current:
            groups.append(BurstGroup(burst_id=next_id, folder=folder, members=current))
            next_id += 1

    return groups


def _belongs_to_same_burst(
    prev: PhotoFeatures, curr: PhotoFeatures, gap_ms: int
) -> bool:
    if prev.timestamp_ms is None or curr.timestamp_ms is None:
        return False
    dt = curr.timestamp_ms - prev.timestamp_ms
    if dt < 0 or dt > gap_ms:
        return False

    # If both have focal lengths and lens zoomed drastically, split burst
    if (
        prev.focal_length_mm
        and curr.focal_length_mm
        and abs(prev.focal_length_mm - curr.focal_length_mm) / max(prev.focal_length_mm, 1.0) > 0.35
    ):
        return False

    # If both detected airplanes, ensure scale didn't abruptly jump to a completely different aircraft
    if prev.has_airplane and curr.has_airplane:
        big = max(prev.span_ratio, curr.span_ratio, 0.01)
        small = min(prev.span_ratio, curr.span_ratio)
        if (small / big) < 0.45 and dt > 600:
            return False

    return True
