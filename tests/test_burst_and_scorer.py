"""Unit tests for burst grouping, orthogonal Star x Color scoring, burst guarantee & personal model."""

from pathlib import Path

from aero_cull.burst import group_bursts
from aero_cull.cache import FeatureCache, PhotoFeatures
from aero_cull.config import CullConfig
from aero_cull.scorer import score_photos


def _feat(
    name: str,
    ts_ms: int,
    focus: float,
    interior: float = None,
    has_plane: bool = True,
    span: float = 0.25,
    area: float = 0.03,
    clip_right: float = 0.0,
    center_x: float = 0.5,
) -> PhotoFeatures:
    return PhotoFeatures(
        path=f"F:\\shoot\\{name}",
        folder="F:\\shoot",
        filename=name,
        file_size=40_000_000,
        mtime_ns=123456789,
        timestamp_ms=ts_ms,
        has_airplane=has_plane,
        confidence=0.9,
        span_ratio=span,
        area_ratio=area,
        center_x=center_x,
        center_y=0.5,
        edge_contact_right=clip_right,
        s1_focus_score=focus,
        s1_interior_peak=focus * 0.6 if interior is None else interior,
    )


def test_burst_grouping_splits_on_gap():
    photos = [
        _feat("DSC0001.ARW", 1000, 30.0),
        _feat("DSC0002.ARW", 1200, 45.0),
        _feat("DSC0003.ARW", 1450, 35.0),
        _feat("DSC0004.ARW", 5000, 32.0),  # 3.55s later -> new burst
    ]
    groups = group_bursts(photos, burst_gap_sec=1.5)
    assert len(groups) == 2
    assert len(groups[0].members) == 3
    assert len(groups[1].members) == 1


def test_orthogonal_star_color_and_burst_guarantee():
    photos = [
        # Burst #1 (sharp action): #2 is best (3★ Green), #1 is sharp alt (1★ Green),
        # #4 is sharp but clipped (1★ Purple — independent color!), #3 is blurry (0★ Red)
        _feat("DSC0001.ARW", 1000, 32.0),
        _feat("DSC0002.ARW", 1100, 48.0),
        _feat("DSC0003.ARW", 1200, 5.0),
        _feat("DSC0004.ARW", 1300, 36.0, clip_right=0.12),
        # Burst #2 (entire action is soft 6.5–8.0): burst guarantee keeps best frame as 2★!
        _feat("DSC0010.ARW", 6000, 6.5),
        _feat("DSC0011.ARW", 6100, 8.0),
        # Burst #3 (no airplane) -> 0★ Red
        _feat("DSC0020.ARW", 12000, 0.0, has_plane=False),
    ]
    cfg = CullConfig.from_preset(
        "balanced",
        allow_closeup=False,
        guarantee_one_per_burst=True,
        use_personal_model=False,
    )
    decs = score_photos(photos, cfg)

    # Burst #1
    assert decs["F:\\shoot\\DSC0002.ARW"].rating == 3
    assert decs["F:\\shoot\\DSC0002.ARW"].color_key == "green"
    assert decs["F:\\shoot\\DSC0001.ARW"].rating == 1
    assert decs["F:\\shoot\\DSC0001.ARW"].color_key == "green"
    assert decs["F:\\shoot\\DSC0004.ARW"].rating == 1
    assert decs["F:\\shoot\\DSC0004.ARW"].color_key == "purple"  # orthogonal framing color!
    assert decs["F:\\shoot\\DSC0003.ARW"].rating == 0
    assert decs["F:\\shoot\\DSC0003.ARW"].color_key == "red"

    # Burst #2: soft action guarantees 1 keeper as 2★
    assert decs["F:\\shoot\\DSC0011.ARW"].rating == 2
    assert decs["F:\\shoot\\DSC0011.ARW"].tier == "backup"
    assert decs["F:\\shoot\\DSC0010.ARW"].rating == 0

    # Burst #3: no airplane
    assert decs["F:\\shoot\\DSC0020.ARW"].rating == 0
    assert decs["F:\\shoot\\DSC0020.ARW"].color_key == "red"

    # Default xmp_write_mode must be 'skip' (protect existing XMP!)
    assert cfg.xmp_write_mode == "skip"


def test_wing_vapor_focus_compensation_and_blue_tag():
    # Burst with 2 frames:
    # - frame A: no vapor, sharp focus=24.0
    # - frame B: heavy wing vapor (vapor_score=78.0) -> standard focus dragged down to 13.5 by mist,
    #            but exposed nose/canopy P98 focus is 26.0!
    # With vapor compensation + quality boost + Blue tag, frame B should be rescued, win 3★, and get Blue!
    f_plain = _feat("DSC0100.ARW", 1000, focus=24.0, interior=14.0)
    f_plain.s1_exposed_focus = 25.0
    f_plain.vapor_score = 22.0
    f_plain.vapor_analyzed = True

    f_vapor = _feat("DSC0101.ARW", 1100, focus=13.5, interior=8.0)
    f_vapor.s1_exposed_focus = 26.0
    f_vapor.vapor_score = 78.0
    f_vapor.vapor_analyzed = True

    cfg = CullConfig.from_preset(
        "balanced",
        use_personal_model=False,
        enable_vapor_detection=True,
        vapor_threshold=55.0,
        vapor_focus_compensation=True,
        vapor_quality_boost=0.25,
        vapor_tag_blue=True,
    )
    decs = score_photos([f_plain, f_vapor], cfg)

    dv = decs[f_vapor.path]
    dp = decs[f_plain.path]
    assert dv.has_vapor is True
    assert dv.rating == 3
    assert dv.color_key == "blue"
    assert "水汽涡" in dv.reason
    assert dp.has_vapor is False
    assert dp.rating == 1
    assert dp.color_key == "green"


def test_sqlite_cache_roundtrip(tmp_path: Path):
    db = tmp_path / "cache.db"
    f1 = _feat("DSC0100.ARW", 10000, 55.5)
    f1.has_stage2 = True
    f1.s2_focus_score = 72.4

    with FeatureCache(db) as cache:
        cache.upsert_many([f1])
        hit = cache.get_valid_batch([(f1.path, f1.file_size, f1.mtime_ns)])
        assert f1.path in hit
        assert hit[f1.path].has_stage2 is True
        assert hit[f1.path].active_focus_score == 72.4

        miss = cache.get_valid_batch([(f1.path, f1.file_size, f1.mtime_ns + 1)])
        assert f1.path not in miss
