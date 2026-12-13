"""SQLite local feature cache for resumable scans and 1-2 second threshold re-scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import sqlite3

from .config import default_cache_db_path

EXTRACTOR_VERSION = 2


@dataclass
class PhotoFeatures:
    """Cached per-photo features needed for instant re-scoring without re-reading .ARW files."""

    path: str
    folder: str
    filename: str
    file_size: int
    mtime_ns: int
    extractor_version: int = EXTRACTOR_VERSION

    # EXIF metadata
    timestamp_ms: Optional[int] = None
    camera_model: str = ""
    focal_length_mm: Optional[float] = None
    shutter_sec: Optional[float] = None
    iso: Optional[int] = None
    preview_width: int = 0
    preview_height: int = 0

    # Detection & framing
    has_airplane: bool = False
    aircraft_count: int = 0
    confidence: float = 0.0
    span_ratio: float = 0.0
    area_ratio: float = 0.0
    center_x: float = 0.5
    center_y: float = 0.5
    edge_contact_left: float = 0.0
    edge_contact_right: float = 0.0
    edge_contact_top: float = 0.0
    edge_contact_bottom: float = 0.0

    # Stage 1 preview focus metrics
    s1_focus_score: float = 0.0
    s1_interior_peak: float = 0.0
    s1_acutance_ratio: float = 1.0
    s1_noise_floor: float = 0.0
    s1_bg_peak: float = 0.0
    s1_fg_bg_ratio: float = 10.0

    # Stage 2 LibRaw true-pixel focus metrics (optional; populated when Stage 2 ran)
    has_stage2: bool = False
    s2_focus_score: float = 0.0
    s2_interior_peak: float = 0.0
    s2_acutance_ratio: float = 1.0
    s2_noise_floor: float = 0.0
    s2_bg_peak: float = 0.0
    s2_fg_bg_ratio: float = 10.0
    s2_long_edge: int = 0

    # Wing-surface vapor / LERX vortex detection & exposed-structure focus compensation
    vapor_score: float = 0.0
    vapor_analyzed: bool = False
    s1_exposed_focus: float = 0.0
    s2_exposed_focus: float = 0.0

    @property
    def active_focus_score(self) -> float:
        return self.s2_focus_score if self.has_stage2 else self.s1_focus_score

    @property
    def active_exposed_focus(self) -> float:
        raw = self.s2_exposed_focus if self.has_stage2 else self.s1_exposed_focus
        return raw if raw > 0.0 else self.active_focus_score

    @property
    def active_acutance_ratio(self) -> float:
        return self.s2_acutance_ratio if self.has_stage2 else self.s1_acutance_ratio

    @property
    def active_bg_peak(self) -> float:
        return self.s2_bg_peak if self.has_stage2 else self.s1_bg_peak

    @property
    def active_fg_bg_ratio(self) -> float:
        return self.s2_fg_bg_ratio if self.has_stage2 else self.s1_fg_bg_ratio


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS photo_features (
    path TEXT PRIMARY KEY,
    folder TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    extractor_version INTEGER NOT NULL,
    timestamp_ms INTEGER,
    camera_model TEXT,
    focal_length_mm REAL,
    shutter_sec REAL,
    iso INTEGER,
    preview_width INTEGER,
    preview_height INTEGER,
    has_airplane INTEGER,
    aircraft_count INTEGER,
    confidence REAL,
    span_ratio REAL,
    area_ratio REAL,
    center_x REAL,
    center_y REAL,
    edge_contact_left REAL,
    edge_contact_right REAL,
    edge_contact_top REAL,
    edge_contact_bottom REAL,
    s1_focus_score REAL,
    s1_interior_peak REAL,
    s1_acutance_ratio REAL,
    s1_noise_floor REAL,
    s1_bg_peak REAL,
    s1_fg_bg_ratio REAL,
    has_stage2 INTEGER,
    s2_focus_score REAL,
    s2_interior_peak REAL,
    s2_acutance_ratio REAL,
    s2_noise_floor REAL,
    s2_bg_peak REAL,
    s2_fg_bg_ratio REAL,
    s2_long_edge INTEGER,
    vapor_score REAL DEFAULT 0.0,
    vapor_analyzed INTEGER DEFAULT 0,
    s1_exposed_focus REAL DEFAULT 0.0,
    s2_exposed_focus REAL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_photo_features_folder ON photo_features(folder);
"""

_MIGRATION_COLUMNS = [
    ("vapor_score", "REAL DEFAULT 0.0"),
    ("vapor_analyzed", "INTEGER DEFAULT 0"),
    ("s1_exposed_focus", "REAL DEFAULT 0.0"),
    ("s2_exposed_focus", "REAL DEFAULT 0.0"),
]

_COLUMNS = [
    "path", "folder", "filename", "file_size", "mtime_ns", "extractor_version",
    "timestamp_ms", "camera_model", "focal_length_mm", "shutter_sec", "iso",
    "preview_width", "preview_height",
    "has_airplane", "aircraft_count", "confidence", "span_ratio", "area_ratio",
    "center_x", "center_y",
    "edge_contact_left", "edge_contact_right", "edge_contact_top", "edge_contact_bottom",
    "s1_focus_score", "s1_interior_peak", "s1_acutance_ratio", "s1_noise_floor",
    "s1_bg_peak", "s1_fg_bg_ratio",
    "has_stage2", "s2_focus_score", "s2_interior_peak", "s2_acutance_ratio",
    "s2_noise_floor", "s2_bg_peak", "s2_fg_bg_ratio", "s2_long_edge",
    "vapor_score", "vapor_analyzed", "s1_exposed_focus", "s2_exposed_focus",
]


class FeatureCache:
    """Thread-safe SQLite store for extracted photo features."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or default_cache_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.executescript(_SCHEMA_SQL)
        # Seamlessly migrate existing cache databases without losing cached features
        existing_cols = {
            row[1] for row in self._conn.execute("PRAGMA table_info(photo_features)").fetchall()
        }
        for col_name, col_def in _MIGRATION_COLUMNS:
            if col_name not in existing_cols:
                self._conn.execute(f"ALTER TABLE photo_features ADD COLUMN {col_name} {col_def}")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "FeatureCache":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def get_valid_batch(
        self,
        file_stats: List[Tuple[str, int, int]],
        require_stage2: bool = False,
        require_vapor: bool = False,
    ) -> Dict[str, PhotoFeatures]:
        """Return cached features matching (path, file_size, mtime_ns, extractor_version)."""
        if not file_stats:
            return {}
        stat_map = {p: (sz, mt) for p, sz, mt in file_stats}
        found: Dict[str, PhotoFeatures] = {}
        cols_sql = ", ".join(_COLUMNS)

        # Query in chunks of 500 to stay well under SQLite variable limit
        paths = list(stat_map.keys())
        for i in range(0, len(paths), 500):
            chunk = paths[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            cur = self._conn.execute(
                f"SELECT {cols_sql} FROM photo_features WHERE path IN ({placeholders})",
                chunk,
            )
            for row in cur.fetchall():
                feat = self._row_to_features(row)
                expected = stat_map.get(feat.path)
                if expected is None:
                    continue
                if (
                    feat.file_size == expected[0]
                    and feat.mtime_ns == expected[1]
                    and feat.extractor_version == EXTRACTOR_VERSION
                ):
                    if require_stage2 and feat.has_airplane and not feat.has_stage2:
                        continue
                    if require_vapor and feat.has_airplane and not feat.vapor_analyzed:
                        continue
                    found[feat.path] = feat
        return found

    def upsert_many(self, items: Iterable[PhotoFeatures]) -> None:
        rows = [self._features_to_row(item) for item in items]
        if not rows:
            return
        cols_sql = ", ".join(_COLUMNS)
        placeholders = ", ".join("?" for _ in _COLUMNS)
        self._conn.executemany(
            f"INSERT OR REPLACE INTO photo_features ({cols_sql}) VALUES ({placeholders})",
            rows,
        )
        self._conn.commit()

    def load_for_folder(self, root_folder: Path, recursive: bool = True) -> List[PhotoFeatures]:
        root_str = str(root_folder.resolve())
        cols_sql = ", ".join(_COLUMNS)
        if recursive:
            prefix = root_str.rstrip("\\/") + "\\"
            cur = self._conn.execute(
                f"SELECT {cols_sql} FROM photo_features WHERE folder = ? OR folder LIKE ?",
                (root_str, prefix + "%"),
            )
        else:
            cur = self._conn.execute(
                f"SELECT {cols_sql} FROM photo_features WHERE folder = ?",
                (root_str,),
            )
        return [self._row_to_features(r) for r in cur.fetchall()]

    @staticmethod
    def _features_to_row(f: PhotoFeatures) -> tuple:
        return (
            f.path, f.folder, f.filename, f.file_size, f.mtime_ns, f.extractor_version,
            f.timestamp_ms, f.camera_model, f.focal_length_mm, f.shutter_sec, f.iso,
            f.preview_width, f.preview_height,
            int(f.has_airplane), f.aircraft_count, f.confidence, f.span_ratio, f.area_ratio,
            f.center_x, f.center_y,
            f.edge_contact_left, f.edge_contact_right, f.edge_contact_top, f.edge_contact_bottom,
            f.s1_focus_score, f.s1_interior_peak, f.s1_acutance_ratio, f.s1_noise_floor,
            f.s1_bg_peak, f.s1_fg_bg_ratio,
            int(f.has_stage2), f.s2_focus_score, f.s2_interior_peak, f.s2_acutance_ratio,
            f.s2_noise_floor, f.s2_bg_peak, f.s2_fg_bg_ratio, f.s2_long_edge,
            f.vapor_score, int(f.vapor_analyzed), f.s1_exposed_focus, f.s2_exposed_focus,
        )

    @staticmethod
    def _row_to_features(r: tuple) -> PhotoFeatures:
        return PhotoFeatures(
            path=r[0], folder=r[1], filename=r[2], file_size=r[3], mtime_ns=r[4],
            extractor_version=r[5],
            timestamp_ms=r[6], camera_model=r[7] or "", focal_length_mm=r[8],
            shutter_sec=r[9], iso=r[10], preview_width=r[11] or 0, preview_height=r[12] or 0,
            has_airplane=bool(r[13]), aircraft_count=r[14] or 0, confidence=r[15] or 0.0,
            span_ratio=r[16] or 0.0, area_ratio=r[17] or 0.0,
            center_x=r[18] if r[18] is not None else 0.5,
            center_y=r[19] if r[19] is not None else 0.5,
            edge_contact_left=r[20] or 0.0, edge_contact_right=r[21] or 0.0,
            edge_contact_top=r[22] or 0.0, edge_contact_bottom=r[23] or 0.0,
            s1_focus_score=r[24] or 0.0, s1_interior_peak=r[25] or 0.0,
            s1_acutance_ratio=r[26] or 1.0, s1_noise_floor=r[27] or 0.0,
            s1_bg_peak=r[28] or 0.0, s1_fg_bg_ratio=r[29] if r[29] is not None else 10.0,
            has_stage2=bool(r[30]), s2_focus_score=r[31] or 0.0,
            s2_interior_peak=r[32] or 0.0, s2_acutance_ratio=r[33] or 1.0,
            s2_noise_floor=r[34] or 0.0, s2_bg_peak=r[35] or 0.0,
            s2_fg_bg_ratio=r[36] if r[36] is not None else 10.0, s2_long_edge=r[37] or 0,
            vapor_score=r[38] or 0.0, vapor_analyzed=bool(r[39]),
            s1_exposed_focus=r[40] or 0.0, s2_exposed_focus=r[41] or 0.0,
        )
