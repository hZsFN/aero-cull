"""Unit tests for config profile persistence and AeroCull Studio GUI synchronization."""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from aero_cull.cache import PhotoFeatures
from aero_cull.config import (
    CullConfig,
    delete_named_profile,
    load_saved_profiles,
    save_named_profile,
)
from aero_cull.gui import DARKROOM_QSS, AeroCullWindow


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(DARKROOM_QSS)
    return app


def test_profile_persistence_roundtrip(tmp_path: Path):
    prof_file = tmp_path / "profiles.json"
    cfg = CullConfig.from_preset(
        "strict",
        allow_closeup=True,
        sharp_reject_threshold=21.5,
        rating_best=4,
        color_sharp="blue",
        batch_size=6,
    )
    save_named_profile("航展特写", cfg, path=prof_file)
    loaded = load_saved_profiles(path=prof_file)
    assert "航展特写" in loaded

    restored = CullConfig.from_dict(loaded["航展特写"])
    assert restored.allow_closeup is True
    assert restored.sharp_reject_threshold == 21.5
    assert restored.rating_best == 4
    assert restored.color_sharp == "blue"
    assert restored.batch_size == 6

    delete_named_profile("航展特写", path=prof_file)
    assert "航展特写" not in load_saved_profiles(path=prof_file)


def test_gui_all_controls_sync_and_live_rescore():
    _get_app()
    win = AeroCullWindow()

    # Tweak controls across Focus, Framing, Burst, Model, and XMP inspector tabs
    win.ctrl_reject_sharp.setValue(22.0)
    win.ctrl_borderline_sharp.setValue(35.0)
    win.ctrl_burst_rel_floor.setValue(75)
    win.ctrl_bg_misfocus_ratio.setValue(0.42)
    win.closeup_cb.setChecked(True)
    win.ctrl_min_span.setValue(18)
    win.ctrl_burst_gap.setValue(2.5)
    win.ctrl_keep_top_k.setValue(2)
    win.ctrl_conf.setValue(0.25)
    win.ctrl_batch_size.setValue(6)
    win.rating_best_spin.setValue(4)
    win.guarantee_cb.setChecked(True)

    cfg = win.build_config()
    assert cfg.xmp_write_mode == "skip"
    assert cfg.guarantee_one_per_burst is True
    assert cfg.sharp_reject_threshold == 22.0
    assert cfg.sharp_borderline_threshold == 35.0
    assert abs(cfg.burst_rel_sharp_floor - 0.75) < 1e-6
    assert abs(cfg.bg_misfocus_ratio - 0.42) < 1e-6
    assert cfg.allow_closeup is True
    assert abs(cfg.min_span_ratio - 0.18) < 1e-6
    assert cfg.burst_gap_sec == 2.5
    assert cfg.burst_keep_top_k == 2
    assert abs(cfg.conf_threshold - 0.25) < 1e-6
    assert cfg.batch_size == 6
    assert cfg.rating_best == 4

    # Live preview with synthetic features immediately updates table & counts
    feats = [
        PhotoFeatures(
            path="F:\\test\\DSC0001.ARW",
            folder="F:\\test",
            filename="DSC0001.ARW",
            file_size=40_000_000,
            mtime_ns=1,
            timestamp_ms=1000,
            has_airplane=True,
            span_ratio=0.35,
            area_ratio=0.05,
            s1_focus_score=48.0,
            s1_interior_peak=26.0,
        ),
        PhotoFeatures(
            path="F:\\test\\DSC0002.ARW",
            folder="F:\\test",
            filename="DSC0002.ARW",
            file_size=40_000_000,
            mtime_ns=1,
            timestamp_ms=1100,
            has_airplane=True,
            span_ratio=0.35,
            area_ratio=0.05,
            s1_focus_score=14.0,
            s1_interior_peak=8.0,
        ),
    ]
    win.load_features_for_preview(feats)
    assert win.table_model.rowCount() == 2
    assert "精选 1" in win.pill_best.text()
    assert "未选 1" in win.pill_rej.text()
    win.close()


def test_gui_virtual_table_6000_rows_instant_filter():
    import time

    _get_app()
    win = AeroCullWindow()
    feats = [
        PhotoFeatures(
            path=f"F:\\stress\\DSC{i:05d}.ARW",
            folder="F:\\stress",
            filename=f"DSC{i:05d}.ARW",
            file_size=40_000_000,
            mtime_ns=1,
            timestamp_ms=1000 + (i // 5) * 4000 + (i % 5) * 100,
            has_airplane=(i % 10 != 0),
            span_ratio=0.22,
            area_ratio=0.02,
            s1_focus_score=float(5 + (i % 45)),
            s1_interior_peak=float(3 + (i % 25)),
        )
        for i in range(6000)
    ]
    win.load_features_for_preview(feats)
    assert win.table_model.rowCount() == 6000

    t0 = time.perf_counter()
    win._set_tier_filter("best")
    t1 = time.perf_counter()
    assert win.table_model.rowCount() > 0
    assert (t1 - t0) < 0.25, f"Filtering 6000 rows took {(t1-t0)*1000:.1f}ms"

    t2 = time.perf_counter()
    win.table_model.sort(4)
    win._set_tier_filter("all")
    t3 = time.perf_counter()
    assert win.table_model.rowCount() == 6000
    assert (t3 - t2) < 0.25, f"Sorting + restoring 6000 rows took {(t3-t2)*1000:.1f}ms"
    win.close()


def test_gui_table_displays_disk_xmp_protection_and_stale_badges():
    from PySide6.QtCore import Qt
    from aero_cull.xmp_writer import ExistingXMPState

    _get_app()
    win = AeroCullWindow()
    feats = [
        PhotoFeatures(
            path="F:\\test_xmp\\DSC00002.ARW",
            folder="F:\\test_xmp",
            filename="DSC00002.ARW",
            file_size=40_000_000,
            mtime_ns=1,
            timestamp_ms=1000,
            has_airplane=True,
            span_ratio=0.35,
            area_ratio=0.05,
            s1_focus_score=10.0,
            s1_interior_peak=6.0,
        ),
        PhotoFeatures(
            path="F:\\test_xmp\\DSC00358.ARW",
            folder="F:\\test_xmp",
            filename="DSC00358.ARW",
            file_size=40_000_000,
            mtime_ns=1,
            timestamp_ms=8000,
            has_airplane=True,
            span_ratio=0.35,
            area_ratio=0.05,
            s1_focus_score=8.0,
            s1_interior_peak=5.0,
        ),
    ]
    disk_states = {
        "F:\\test_xmp\\DSC00002.ARW": ExistingXMPState(
            exists=True, rating=3, label="Green", xmptk="AeroCull XMP 1.0", is_aerocull_only=True
        ),
        "F:\\test_xmp\\DSC00358.ARW": ExistingXMPState(
            exists=True, rating=4, label="Blue", xmptk="XMP Core 5.6.0", is_aerocull_only=False
        ),
    }

    # Switch to upgrade_only mode and load preview with known disk states
    idx = win.xmp_mode_combo.findData("upgrade_only")
    assert idx >= 0
    win.xmp_mode_combo.setCurrentIndex(idx)
    win.load_features_for_preview(feats, disk_xmp_states=disk_states)

    displays = {}
    for r in range(win.table_model.rowCount()):
        fname = win.table_model.data(win.table_model.index(r, 0), Qt.ItemDataRole.DisplayRole)
        star = win.table_model.data(win.table_model.index(r, 1), Qt.ItemDataRole.DisplayRole)
        displays[fname] = star

    assert "(旧3★)" in displays["DSC00002.ARW"]
    assert "(手4★)" in displays["DSC00358.ARW"]
    assert "FRV手标保留 1" in win.stage_summary_lbl.text()
    assert "旧标待刷新 1" in win.stage_summary_lbl.text()
    win.close()
