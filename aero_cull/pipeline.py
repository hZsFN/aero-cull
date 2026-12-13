"""Main producer-consumer culling pipeline: ARW I/O -> GPU YOLO -> LibRaw Focus -> Burst -> XMP."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import threading
import time

import numpy as np

from .arw_reader import ArwMetadata, decode_arw_libraw_half, read_arw_preview_and_exif
from .cache import FeatureCache, PhotoFeatures
from .config import CullConfig, FRVPreferences, detect_frv_preferences, resolve_label_map
from .detector import AirplaneDetector, DetectionResult
from .focus_peaking import FocusMetrics, compute_aircraft_focus_peaking
from .framing import analyze_framing
from .scorer import CullDecision, score_photos
from .vapor import WingVaporDetector, crop_aircraft_for_vapor
from .xmp_writer import write_xmp_rating_label

SUPPORTED_RAW_EXTS = {".arw"}


@dataclass
class ProgressUpdate:
    stage: str  # 'discover', 'load_model', 'analyze', 'score', 'write_xmp', 'done', 'cancelled'
    message: str
    done: int = 0
    total: int = 0
    rate_fps: float = 0.0
    eta_sec: float = 0.0
    stage2_count: int = 0
    cached_count: int = 0
    device_label: str = ""
    vram_mb: int = 0
    counts: Dict[str, int] = field(
        default_factory=lambda: {"best": 0, "backup": 0, "focus_ok": 0, "reject": 0, "vapor": 0}
    )


@dataclass
class RunSummary:
    folder: str
    total_files: int = 0
    analyzed_now: int = 0
    from_cache: int = 0
    stage2_refined: int = 0
    xmp_created: int = 0
    xmp_updated: int = 0
    xmp_skipped: int = 0
    xmp_dry_run: int = 0
    elapsed_sec: float = 0.0
    cancelled: bool = False
    device_label: str = ""
    counts: Dict[str, int] = field(
        default_factory=lambda: {"best": 0, "backup": 0, "focus_ok": 0, "reject": 0, "vapor": 0}
    )
    decisions: Dict[str, CullDecision] = field(default_factory=dict)


ProgressCallback = Callable[[ProgressUpdate], None]


def discover_arw_files(folder: Path, recursive: bool = True) -> List[Path]:
    """Find Sony .ARW files sorted sequentially by directory and filename."""
    root = folder.resolve()
    if not root.exists():
        return []
    iterator = root.rglob("*") if recursive else root.iterdir()
    files = [
        p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_RAW_EXTS
    ]
    files.sort(key=lambda p: (str(p.parent).lower(), p.name.lower()))
    return files


def _should_run_stage2(
    feat: PhotoFeatures,
    cfg: CullConfig,
) -> bool:
    if not feat.has_airplane:
        return False
    if cfg.decode_mode == "preview":
        return False
    if cfg.decode_mode == "libraw":
        return True

    # Smart two-stage policy:
    # Modern Sony bodies (e.g. A7V/A7RV/A1) embed full-res 33-61MP JPEGs (>= 2400px long edge),
    # which ALREADY exceed LibRaw half-size resolution. Only run LibRaw Stage 2 when the
    # embedded preview is low-res (e.g. older 1616x1080 Sony previews) and shot isn't a hopeless smear.
    long_edge = max(feat.preview_width, feat.preview_height)
    if long_edge < cfg.preview_min_long_edge and feat.s1_focus_score >= 6.0:
        return True
    return False


def _run_stage2_single(
    raw_path: Path, mask: np.ndarray
) -> Optional[FocusMetrics]:
    img_raw = decode_arw_libraw_half(raw_path)
    if img_raw is None:
        return None
    return compute_aircraft_focus_peaking(img_raw, mask, used_libraw=True)


def run_scan_pipeline(
    folder: Path,
    cfg: CullConfig,
    frv_prefs: Optional[FRVPreferences] = None,
    cache_db_path: Optional[Path] = None,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    detector: Optional[AirplaneDetector] = None,
) -> RunSummary:
    """Execute full two-stage ARW scan, feature caching, burst scoring, and XMP writing."""
    t0 = time.perf_counter()
    root = folder.resolve()
    prefs = frv_prefs or detect_frv_preferences()
    summary = RunSummary(folder=str(root))

    def _emit(upd: ProgressUpdate) -> None:
        if progress_cb:
            progress_cb(upd)

    def _is_cancelled() -> bool:
        return bool(cancel_event and cancel_event.is_set())

    _emit(ProgressUpdate(stage="discover", message=f"正在扫描目录 {root} 中的 .ARW 文件..."))
    files = discover_arw_files(root, recursive=cfg.recursive)
    summary.total_files = len(files)
    if not files:
        summary.elapsed_sec = time.perf_counter() - t0
        _emit(ProgressUpdate(stage="done", message="未找到 .ARW 文件", done=0, total=0))
        return summary

    # Stat files once & check SQLite cache
    file_stats: List[Tuple[str, int, int]] = []
    path_lookup: Dict[str, Path] = {}
    for p in files:
        try:
            st = p.stat()
            ps = str(p)
            file_stats.append((ps, st.st_size, st.st_mtime_ns))
            path_lookup[ps] = p
        except OSError:
            continue

    require_s2 = cfg.decode_mode == "libraw"
    require_vapor = cfg.enable_vapor_detection
    with FeatureCache(cache_db_path) as cache:
        cached_map = cache.get_valid_batch(
            file_stats, require_stage2=require_s2, require_vapor=require_vapor
        )
        summary.from_cache = len(cached_map)
        todo_paths = [path_lookup[ps] for ps, _, _ in file_stats if ps not in cached_map]
        all_features: Dict[str, PhotoFeatures] = dict(cached_map)

        vapor_detector: Optional[WingVaporDetector] = None
        if todo_paths and not _is_cancelled():
            if detector is None:
                _emit(
                    ProgressUpdate(
                        stage="load_model",
                        message=f"正在加载 {cfg.model_name} 飞机分割模型...",
                        done=len(cached_map),
                        total=len(file_stats),
                        cached_count=len(cached_map),
                    )
                )
                detector = AirplaneDetector(
                    model_name=cfg.model_name,
                    imgsz=cfg.imgsz,
                    conf=cfg.conf_threshold,
                )
            summary.device_label = detector.device_label

            if cfg.enable_vapor_detection:
                _emit(
                    ProgressUpdate(
                        stage="load_model",
                        message="正在加载 CLIP 机翼水汽涡语义识别模型...",
                        done=len(cached_map),
                        total=len(file_stats),
                        cached_count=len(cached_map),
                    )
                )
                try:
                    vapor_detector = WingVaporDetector()
                except Exception:
                    vapor_detector = None

            chunk_size = max(cfg.batch_size * 2, 16)
            analyze_start = time.perf_counter()
            done_new = 0
            stage2_total = 0

            with (
                ThreadPoolExecutor(max_workers=max(1, cfg.io_workers)) as io_pool,
                ThreadPoolExecutor(max_workers=max(1, cfg.libraw_workers)) as raw_pool,
            ):
                chunks = [
                    todo_paths[i : i + chunk_size]
                    for i in range(0, len(todo_paths), chunk_size)
                ]

                def _submit_read(paths_batch: List[Path]):
                    return [io_pool.submit(read_arw_preview_and_exif, p) for p in paths_batch]

                next_futs = _submit_read(chunks[0]) if chunks else None

                for c_idx, chunk_paths in enumerate(chunks):
                    if _is_cancelled():
                        summary.cancelled = True
                        break

                    # Gather current chunk I/O and immediately prefetch next chunk in background!
                    cur_futs = next_futs
                    if c_idx + 1 < len(chunks):
                        next_futs = _submit_read(chunks[c_idx + 1])
                    else:
                        next_futs = None

                    # 1. Collect Stage-1 embedded JPEG preview + EXIF header results
                    read_results = [f.result() for f in cur_futs]

                    valid_items: List[Tuple[Path, np.ndarray, ArwMetadata]] = []
                    failed_feats: List[PhotoFeatures] = []
                    for p, (img, meta) in zip(chunk_paths, read_results):
                        if img is None:
                            failed_feats.append(
                                PhotoFeatures(
                                    path=str(p),
                                    folder=str(p.parent),
                                    filename=p.name,
                                    file_size=meta.file_size,
                                    mtime_ns=meta.mtime_ns,
                                    timestamp_ms=meta.timestamp_ms,
                                    has_airplane=False,
                                )
                            )
                        else:
                            valid_items.append((p, img, meta))

                    # 2. Batched GPU YOLO11-seg inference
                    chunk_feats: List[PhotoFeatures] = list(failed_feats)
                    stage1_focus_jobs: List[Tuple[int, np.ndarray, DetectionResult, Path]] = []

                    for b_start in range(0, len(valid_items), cfg.batch_size):
                        sub = valid_items[b_start : b_start + cfg.batch_size]
                        imgs = [x[1] for x in sub]
                        dets: List[DetectionResult] = detector.detect_batch(imgs)

                        for (p, img, meta), det in zip(sub, dets):
                            feat = PhotoFeatures(
                                path=str(p),
                                folder=str(p.parent),
                                filename=p.name,
                                file_size=meta.file_size,
                                mtime_ns=meta.mtime_ns,
                                timestamp_ms=meta.timestamp_ms,
                                camera_model=meta.camera_model,
                                focal_length_mm=meta.focal_length_mm,
                                shutter_sec=meta.shutter_sec,
                                iso=meta.iso,
                                preview_width=meta.preview_width,
                                preview_height=meta.preview_height,
                                has_airplane=det.has_airplane,
                                aircraft_count=det.aircraft_count,
                                confidence=round(det.confidence, 4),
                            )
                            idx_in_chunk = len(chunk_feats)
                            chunk_feats.append(feat)
                            if det.has_airplane and det.primary_mask is not None:
                                stage1_focus_jobs.append((idx_in_chunk, img, det, p))

                    # 2a. Batched GPU CLIP wing-surface vapor detection on tight aircraft crops (~4ms/crop)
                    if vapor_detector is not None and stage1_focus_jobs:
                        crops = [
                            crop_aircraft_for_vapor(img_c, det_c.bbox_norm)
                            for _idx, img_c, det_c, _p in stage1_focus_jobs
                        ]
                        vscores = vapor_detector.score_crops(crops)
                        for (idx_c, _img_c, _det_c, _p), vs in zip(stage1_focus_jobs, vscores):
                            chunk_feats[idx_c].vapor_score = vs
                            chunk_feats[idx_c].vapor_analyzed = True

                    # 2b. Parallel framing + full-res ROI focus peaking across CPU cores
                    def _analyze_s1(job):
                        idx_c, img_c, det_c, p_c = job
                        fm = analyze_framing(
                            det_c.bbox_norm,
                            det_c.primary_mask,
                            border_margin=cfg.border_margin,
                        )
                        s1 = compute_aircraft_focus_peaking(
                            img_c, det_c.primary_mask, used_libraw=False
                        )
                        return idx_c, fm, s1, det_c.primary_mask, p_c

                    stage2_jobs: List[Tuple[int, Path, np.ndarray]] = []
                    if stage1_focus_jobs:
                        for idx_c, fm, s1, pmask, p_c in raw_pool.map(_analyze_s1, stage1_focus_jobs):
                            feat = chunk_feats[idx_c]
                            feat.span_ratio = round(fm.span_ratio, 4)
                            feat.area_ratio = round(fm.area_ratio, 5)
                            feat.center_x = round(fm.center_x, 4)
                            feat.center_y = round(fm.center_y, 4)
                            feat.edge_contact_left = round(fm.edge_contact_left, 4)
                            feat.edge_contact_right = round(fm.edge_contact_right, 4)
                            feat.edge_contact_top = round(fm.edge_contact_top, 4)
                            feat.edge_contact_bottom = round(fm.edge_contact_bottom, 4)

                            feat.s1_focus_score = s1.focus_score
                            feat.s1_exposed_focus = s1.exposed_focus_score
                            feat.s1_interior_peak = s1.interior_peak
                            feat.s1_acutance_ratio = s1.acutance_ratio
                            feat.s1_noise_floor = s1.noise_floor
                            feat.s1_bg_peak = s1.bg_peak
                            feat.s1_fg_bg_ratio = s1.fg_bg_ratio

                            if _should_run_stage2(feat, cfg):
                                stage2_jobs.append((idx_c, p_c, pmask))

                    # 3. Parallel Stage-2 LibRaw true-pixel focus peaking refinement
                    if stage2_jobs and not _is_cancelled():
                        futures = [
                            (idx, raw_pool.submit(_run_stage2_single, p, mask))
                            for idx, p, mask in stage2_jobs
                        ]
                        for idx, fut in futures:
                            s2 = fut.result()
                            if s2 is not None:
                                f = chunk_feats[idx]
                                f.has_stage2 = True
                                f.s2_focus_score = s2.focus_score
                                f.s2_exposed_focus = s2.exposed_focus_score
                                f.s2_interior_peak = s2.interior_peak
                                f.s2_acutance_ratio = s2.acutance_ratio
                                f.s2_noise_floor = s2.noise_floor
                                f.s2_bg_peak = s2.bg_peak
                                f.s2_fg_bg_ratio = s2.fg_bg_ratio
                                f.s2_long_edge = s2.source_long_edge
                                stage2_total += 1

                    # 4. Flush chunk immediately to SQLite cache (resumable!)
                    cache.upsert_many(chunk_feats)
                    for f in chunk_feats:
                        all_features[f.path] = f

                    done_new += len(chunk_paths)
                    elapsed_a = max(time.perf_counter() - analyze_start, 1e-3)
                    rate = done_new / elapsed_a
                    remaining = len(todo_paths) - done_new
                    eta = remaining / max(rate, 1e-3)
                    vram_mb = detector.vram_used_mb()
                    vram_txt = f" | 显存 {vram_mb}MB" if vram_mb > 0 else ""
                    _emit(
                        ProgressUpdate(
                            stage="analyze",
                            message=(
                                f"正在分析 ({summary.device_label}{vram_txt}): "
                                f"{len(cached_map) + done_new}/{len(file_stats)}"
                                + (f" [LibRaw 精算 {stage2_total} 张]" if stage2_total else "")
                            ),
                            done=len(cached_map) + done_new,
                            total=len(file_stats),
                            rate_fps=rate,
                            eta_sec=eta,
                            stage2_count=stage2_total,
                            cached_count=len(cached_map),
                            device_label=summary.device_label,
                            vram_mb=vram_mb,
                        )
                    )

            summary.analyzed_now = done_new
            summary.stage2_refined = stage2_total

    if summary.cancelled:
        summary.elapsed_sec = time.perf_counter() - t0
        _emit(
            ProgressUpdate(
                stage="cancelled",
                message="已取消（已完成文件的特征已保存在本地缓存中，下次可断点续跑）",
                done=len(all_features),
                total=len(file_stats),
            )
        )
        return summary

    # 5. Burst grouping & 4-tier scoring
    _emit(
        ProgressUpdate(
            stage="score",
            message="正在进行连拍分组与四档评分...",
            done=len(all_features),
            total=len(file_stats),
        )
    )
    decisions = score_photos(list(all_features.values()), cfg)
    summary.decisions = decisions
    for d in decisions.values():
        summary.counts[d.tier] = summary.counts.get(d.tier, 0) + 1
        if d.has_vapor:
            summary.counts["vapor"] = summary.counts.get("vapor", 0) + 1

    # 6. Write XMP sidecars
    _write_decisions_to_xmp(decisions, cfg, prefs, summary, _emit, _is_cancelled)

    summary.elapsed_sec = time.perf_counter() - t0
    _emit(
        ProgressUpdate(
            stage="done",
            message=f"完成！共处理 {summary.total_files} 张，耗时 {summary.elapsed_sec:.1f}s",
            done=summary.total_files,
            total=summary.total_files,
            stage2_count=summary.stage2_refined,
            cached_count=summary.from_cache,
            counts=dict(summary.counts),
        )
    )
    return summary


def rescore_from_cache(
    folder: Path,
    cfg: CullConfig,
    frv_prefs: Optional[FRVPreferences] = None,
    cache_db_path: Optional[Path] = None,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> RunSummary:
    """Re-score and rewrite .xmp files directly from SQLite feature cache in 1-2 seconds."""
    t0 = time.perf_counter()
    root = folder.resolve()
    prefs = frv_prefs or detect_frv_preferences()
    summary = RunSummary(folder=str(root))

    def _emit(upd: ProgressUpdate) -> None:
        if progress_cb:
            progress_cb(upd)

    def _is_cancelled() -> bool:
        return bool(cancel_event and cancel_event.is_set())

    with FeatureCache(cache_db_path) as cache:
        cached = cache.load_for_folder(root, recursive=cfg.recursive)

    # Keep only files that still exist on disk
    features = [f for f in cached if Path(f.path).exists()]
    summary.total_files = len(features)
    summary.from_cache = len(features)

    if not features:
        summary.elapsed_sec = time.perf_counter() - t0
        _emit(
            ProgressUpdate(
                stage="done",
                message="该目录暂无本地特征缓存，请先运行一次完整扫描",
                done=0,
                total=0,
            )
        )
        return summary

    _emit(
        ProgressUpdate(
            stage="score",
            message=f"正在从缓存秒级重算 {len(features)} 张照片...",
            done=0,
            total=len(features),
        )
    )
    decisions = score_photos(features, cfg)
    summary.decisions = decisions
    for d in decisions.values():
        summary.counts[d.tier] = summary.counts.get(d.tier, 0) + 1
        if d.has_vapor:
            summary.counts["vapor"] = summary.counts.get("vapor", 0) + 1

    _write_decisions_to_xmp(decisions, cfg, prefs, summary, _emit, _is_cancelled)

    summary.elapsed_sec = time.perf_counter() - t0
    _emit(
        ProgressUpdate(
            stage="done",
            message=f"秒级重算完成！共更新 {summary.total_files} 张，耗时 {summary.elapsed_sec:.2f}s",
            done=summary.total_files,
            total=summary.total_files,
            cached_count=summary.from_cache,
            counts=dict(summary.counts),
        )
    )
    return summary


def _write_decisions_to_xmp(
    decisions: Dict[str, CullDecision],
    cfg: CullConfig,
    prefs: FRVPreferences,
    summary: RunSummary,
    emit: Callable[[ProgressUpdate], None],
    is_cancelled: Callable[[], bool],
) -> None:
    label_map = resolve_label_map(cfg.label_style_mode, prefs)
    items = list(decisions.values())
    total = len(items)

    for idx, dec in enumerate(items, start=1):
        if is_cancelled():
            summary.cancelled = True
            return
        raw_path = Path(dec.path)
        xmp_path = prefs.xmp_path_for(raw_path)
        label_str = label_map.get(dec.color_key, dec.color_key.title())

        status = write_xmp_rating_label(
            xmp_path=xmp_path,
            rating=dec.rating,
            label=label_str,
            raw_ext=raw_path.suffix.lstrip(".") or "ARW",
            write_mode=cfg.xmp_write_mode,
            dry_run=cfg.dry_run,
        )
        if status == "created":
            summary.xmp_created += 1
        elif status == "updated":
            summary.xmp_updated += 1
        elif status == "skipped":
            summary.xmp_skipped += 1
        elif status == "dry_run":
            summary.xmp_dry_run += 1

        if idx % 100 == 0 or idx == total:
            emit(
                ProgressUpdate(
                    stage="write_xmp",
                    message=f"正在写入 .xmp 侧车文件 ({idx}/{total})...",
                    done=idx,
                    total=total,
                    counts=dict(summary.counts),
                )
            )
