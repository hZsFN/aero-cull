"""Two-stage Sony .ARW reader: ultra-fast embedded preview + EXIF, and LibRaw true-pixel decode."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple
import io

import cv2
import exifread
import numpy as np
import rawpy


@dataclass
class ArwMetadata:
    """Fast header-only EXIF metadata extracted from a Sony .ARW file."""

    path: str
    file_size: int
    mtime_ns: int
    timestamp_ms: Optional[int] = None  # Unix epoch milliseconds (local time)
    orientation: int = 1
    camera_model: str = ""
    focal_length_mm: Optional[float] = None
    shutter_sec: Optional[float] = None
    iso: Optional[int] = None
    f_number: Optional[float] = None
    preview_width: int = 0
    preview_height: int = 0


def _ratio_to_float(val) -> Optional[float]:
    try:
        if hasattr(val, "num") and hasattr(val, "den"):
            return float(val.num) / float(val.den) if val.den else None
        return float(val)
    except Exception:
        return None


def _parse_exif_timestamp_ms(dt_str: str, subsec_str: str = "") -> Optional[int]:
    if not dt_str:
        return None
    try:
        dt = datetime.strptime(dt_str.strip(), "%Y:%m:%d %H:%M:%S")
        ms = 0
        if subsec_str:
            digits = "".join(ch for ch in subsec_str if ch.isdigit())
            if digits:
                ms = int(digits[:3].ljust(3, "0"))
        return int(dt.timestamp() * 1000) + ms
    except Exception:
        return None


def _parse_orientation(tag) -> int:
    if tag is None:
        return 1
    try:
        if hasattr(tag, "values") and tag.values:
            val = tag.values[0]
            if isinstance(val, int):
                return val
        s = str(tag).lower()
        if "90 cw" in s:
            return 6
        if "90 ccw" in s:
            return 8
        if "180" in s:
            return 3
    except Exception:
        pass
    return 1


def apply_exif_orientation(img: np.ndarray, orientation: int) -> np.ndarray:
    """Rotate image to upright orientation matching FastRawViewer display."""
    if orientation == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if orientation == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 8:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def read_arw_exif(path: Path, stat_res=None) -> ArwMetadata:
    """Read key EXIF fields from the ARW file header without decoding sensor data."""
    st = stat_res or path.stat()
    meta = ArwMetadata(
        path=str(path),
        file_size=st.st_size,
        mtime_ns=st.st_mtime_ns,
    )
    try:
        with path.open("rb") as f:
            tags = exifread.process_file(f, details=False, strict=False)
    except Exception:
        return meta

    dt_tag = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
    subsec_tag = tags.get("EXIF SubSecTimeOriginal") or tags.get("EXIF SubSecTime")
    if dt_tag:
        meta.timestamp_ms = _parse_exif_timestamp_ms(
            str(dt_tag), str(subsec_tag) if subsec_tag else ""
        )

    meta.orientation = _parse_orientation(tags.get("Image Orientation"))

    model_tag = tags.get("Image Model")
    if model_tag:
        meta.camera_model = str(model_tag).strip()

    fl_tag = tags.get("EXIF FocalLength")
    if fl_tag and getattr(fl_tag, "values", None):
        meta.focal_length_mm = _ratio_to_float(fl_tag.values[0])

    exp_tag = tags.get("EXIF ExposureTime")
    if exp_tag and getattr(exp_tag, "values", None):
        meta.shutter_sec = _ratio_to_float(exp_tag.values[0])

    fn_tag = tags.get("EXIF FNumber")
    if fn_tag and getattr(fn_tag, "values", None):
        meta.f_number = _ratio_to_float(fn_tag.values[0])

    iso_tag = tags.get("EXIF ISOSpeedRatings") or tags.get("EXIF PhotographicSensitivity")
    if iso_tag and getattr(iso_tag, "values", None):
        try:
            meta.iso = int(iso_tag.values[0])
        except Exception:
            pass

    return meta


def read_arw_preview_and_exif(path: Path) -> Tuple[Optional[np.ndarray], ArwMetadata]:
    """Stage 1: Extract upright BGR embedded preview + EXIF metadata in ~3-10ms."""
    st = path.stat()
    meta = read_arw_exif(path, stat_res=st)

    img: Optional[np.ndarray] = None
    try:
        with rawpy.imread(str(path)) as raw:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                buf = np.frombuffer(thumb.data, dtype=np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if img is not None:
                    # Check if the embedded JPEG itself already has EXIF orientation or needs RAW orientation
                    img = _orient_embedded_preview(img, thumb.data, meta.orientation)
            elif thumb.format == rawpy.ThumbFormat.BITMAP:
                img = cv2.cvtColor(thumb.data, cv2.COLOR_RGB2BGR)
                img = apply_exif_orientation(img, meta.orientation)
    except Exception:
        img = None

    if img is None:
        # Fallback to LibRaw half-size decode if thumbnail is missing/corrupt
        img = decode_arw_libraw_half(path)

    if img is not None:
        meta.preview_height, meta.preview_width = img.shape[:2]

    return img, meta


def _orient_embedded_preview(
    img: np.ndarray, jpeg_bytes: bytes, raw_orientation: int
) -> np.ndarray:
    """Apply orientation safely without double-rotating pre-rotated embedded JPEGs."""
    if raw_orientation in (1, 0):
        return img
    # If the raw orientation says portrait (6 or 8), check whether the decoded JPEG is still landscape.
    h, w = img.shape[:2]
    if raw_orientation in (6, 8):
        if w > h:
            return apply_exif_orientation(img, raw_orientation)
        return img
    if raw_orientation == 3:
        # Check embedded JPEG's own EXIF orientation if present
        try:
            jtags = exifread.process_file(io.BytesIO(jpeg_bytes), details=False, strict=False)
            j_orient = _parse_orientation(jtags.get("Image Orientation"))
            if j_orient == 3:
                return apply_exif_orientation(img, 3)
        except Exception:
            pass
        return apply_exif_orientation(img, 3)
    return img


def decode_arw_libraw_half(path: Path) -> Optional[np.ndarray]:
    """Stage 2: Fast LibRaw half-size true-sensor decode (same LibRaw engine as FastRawViewer)."""
    try:
        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(
                half_size=True,
                no_auto_bright=False,
                auto_bright_thr=0.005,
                use_camera_wb=True,
                output_bps=8,
                demosaic_algorithm=rawpy.DemosaicAlgorithm.PPG,
            )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None
