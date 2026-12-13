"""Configuration, presets, and FastRawViewer Windows registry synchronization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Optional
import json
import os
import sys

DecodeMode = Literal["smart", "preview", "libraw"]
PresetName = Literal["conservative", "balanced", "strict"]
LabelStyleMode = Literal["auto", "lightroom_color", "adobe_bridge", "lightroom_review", "custom"]
XmpWriteMode = Literal["skip", "upgrade_only", "overwrite"]

# Standard FastRawViewer XMP Label Style mappings (Preferences -> XMP -> XMP Label Style)
# Verified against FastRawViewer 2.x registry & manual:
#   0 = Adobe Bridge
#   1 = Color labels / Adobe Lightroom
#   2 = Review status / Adobe Lightroom
#   3 = Custom
LABEL_STYLE_MAPS: Dict[str, Dict[str, str]] = {
    "adobe_bridge": {
        "red": "Select",
        "yellow": "Second",
        "green": "Approved",
        "blue": "Review",
        "purple": "To Do",
    },
    "lightroom_color": {
        "red": "Red",
        "yellow": "Yellow",
        "green": "Green",
        "blue": "Blue",
        "purple": "Purple",
    },
    "lightroom_review": {
        "red": "To Delete",
        "yellow": "Color Correction Needed",
        "green": "Good to Use",
        "blue": "Retouching Needed",
        "purple": "To Print",
    },
}

FRV_STYLE_INDEX_TO_NAME: Dict[int, str] = {
    0: "adobe_bridge",
    1: "lightroom_color",
    2: "lightroom_review",
    3: "custom",
}

FRV_STYLE_DISPLAY_ZH: Dict[str, str] = {
    "adobe_bridge": "Adobe Bridge (Select / Second / Approved / Review / To Do)",
    "lightroom_color": "Adobe Lightroom 颜色标签 (Red / Yellow / Green / Blue / Purple)",
    "lightroom_review": "Adobe Lightroom 审核状态",
    "custom": "FastRawViewer 自定义标签",
}


@dataclass
class FRVPreferences:
    """Detected local FastRawViewer XMP & installation preferences."""

    detected: bool = False
    use_xmp: bool = True
    xmp_naming_scheme: int = 0  # 0 => stem.xmp, 1 => filename.ext.xmp
    label_style_index: int = 1
    label_style_name: str = "lightroom_color"
    color_labels: Dict[str, str] = field(
        default_factory=lambda: dict(LABEL_STYLE_MAPS["lightroom_color"])
    )
    frv_exe: Optional[str] = None

    def label_for(self, color: str) -> str:
        return self.color_labels.get(color, LABEL_STYLE_MAPS["lightroom_color"][color])

    def xmp_path_for(self, raw_path: Path) -> Path:
        if self.xmp_naming_scheme == 1:
            return raw_path.with_name(f"{raw_path.name}.xmp")
        return raw_path.with_suffix(".xmp")


def detect_frv_preferences() -> FRVPreferences:
    """Read FastRawViewer preferences from Windows Registry if available."""
    prefs = FRVPreferences()

    # Locate FastRawViewer executable
    candidate_exes = [
        Path(r"C:\Program Files\LibRaw\FastRawViewer\FastRawViewer.exe"),
        Path(r"C:\Program Files (x86)\LibRaw\FastRawViewer\FastRawViewer.exe"),
    ]
    for exe in candidate_exes:
        if exe.exists():
            prefs.frv_exe = str(exe)
            break

    if sys.platform != "win32":
        return prefs

    try:
        import winreg

        reg_path = r"Software\LibRaw LLC\FastRawViewer\Prefs"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, reg_path) as key:
            prefs.detected = True

            def _read_val(name: str, default):
                try:
                    val, _ = winreg.QueryValueEx(key, name)
                    return val
                except OSError:
                    return default

            prefs.use_xmp = bool(_read_val("UseXMP", 1))
            prefs.xmp_naming_scheme = int(_read_val("XMPNamingScheme", 0))
            style_idx = int(_read_val("XmpLabelStyle", 1))
            prefs.label_style_index = style_idx
            style_name = FRV_STYLE_INDEX_TO_NAME.get(style_idx, "lightroom_color")
            prefs.label_style_name = style_name

            if style_name == "custom":
                prefs.color_labels = {
                    "red": str(_read_val("XmpCustomLabel1", "Red")),
                    "yellow": str(_read_val("XmpCustomLabel2", "Yellow")),
                    "green": str(_read_val("XmpCustomLabel3", "Green")),
                    "blue": str(_read_val("XmpCustomLabel4", "Blue")),
                    "purple": str(_read_val("XmpCustomLabel5", "Purple")),
                }
            else:
                prefs.color_labels = dict(LABEL_STYLE_MAPS[style_name])
    except OSError:
        pass

    return prefs


def resolve_label_map(mode: LabelStyleMode, frv_prefs: FRVPreferences) -> Dict[str, str]:
    """Return the active color->XMP label string mapping."""
    if mode == "auto":
        return dict(frv_prefs.color_labels)
    if mode == "custom":
        return dict(frv_prefs.color_labels)
    return dict(LABEL_STYLE_MAPS.get(mode, LABEL_STYLE_MAPS["lightroom_color"]))


def default_cache_db_path() -> Path:
    """Return the local SQLite cache path outside user photo directories."""
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
    cache_dir = base / "AeroCull"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "cache.db"


def default_model_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
    model_dir = base / "AeroCull" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir


@dataclass
class CullConfig:
    """All tunable parameters for scanning, focus peaking, framing, bursts, and XMP."""

    # Pipeline & model
    preset: PresetName = "balanced"
    decode_mode: DecodeMode = "smart"
    model_name: str = "yolo11s-seg.pt"
    imgsz: int = 800
    conf_threshold: float = 0.18
    batch_size: int = 8
    io_workers: int = 6
    libraw_workers: int = 6
    recursive: bool = True

    # Framing & subject size (calibrated on airshow fighter formations & airliners)
    allow_closeup: bool = False
    border_margin: float = 0.008
    border_contact_min_ratio: float = 0.015  # fraction of border length touched to count as clipped
    min_span_ratio: float = 0.07  # max(bbox_w/W, bbox_h/H); 7% preserves distant formation passes
    min_area_ratio: float = 0.0018  # mask_pixels / (W*H)

    # Focus peaking / sharpness thresholds (calibrated on real Sony A7V airshow ARWs)
    #   < sharp_reject_threshold      => soft / blurry (Red diagnostic; eligible for 2★ burst-guarantee only)
    #   < sharp_borderline_threshold  => borderline focus (Yellow diagnostic)
    #   >= sharp_borderline_threshold => crisp focus (Green diagnostic when framing is clean)
    sharp_reject_threshold: float = 9.0
    sharp_borderline_threshold: float = 18.0
    bg_misfocus_ratio: float = 0.35  # if fg_peak / bg_peak < this & bg very sharp => back/front focus
    bg_min_energy_for_misfocus: float = 45.0

    # Stage 2 smart refinement triggers (only needed when embedded preview is low-res, e.g. <2400px)
    preview_min_long_edge: int = 2400
    stage2_uncertain_low: float = 6.0
    stage2_uncertain_high: float = 35.0

    # Burst grouping, per-action guarantee & personal preference model
    burst_gap_sec: float = 1.5
    burst_keep_top_k: int = 1
    burst_rel_sharp_floor: float = 0.62  # frames below 62% of burst winner drop to 0★ (when winner is sharp)
    burst_pose_diff_keep: float = 0.16  # if another sharp frame moved significantly (>16% shift), allow bonus keep
    guarantee_one_per_burst: bool = True  # keep at least 1 best frame per action/burst (2★ if soft)
    guarantee_min_focus: float = 3.5  # minimum focus floor so blank/unusable smears aren't guaranteed
    use_personal_model: bool = True
    personal_model_weight: float = 0.45  # blend ratio between personal preference model and optical score

    # Wing-surface vapor / LERX vortex detection & focus compensation
    enable_vapor_detection: bool = True
    vapor_threshold: float = 55.0  # CLIP score [0..100] above which a photo is flagged as wing vapor
    vapor_focus_compensation: bool = True  # compensate focus using exposed nose/canopy/tail P98 detail
    vapor_quality_boost: float = 0.25  # +25% intra-burst priority boost for wing-vapor shots
    vapor_tag_blue: bool = True  # tag kept vapor shots with Blue color label in FastRawViewer

    # XMP output policy:
    #   'skip'         => default, never modify any existing .xmp file
    #   'upgrade_only' => only overwrite an existing .xmp if new rating > existing rating (never downgrade!)
    #   'overwrite'    => unconditionally overwrite xmp:Rating & xmp:Label (still preserves crs:*/libraw:*)
    xmp_write_mode: XmpWriteMode = "skip"
    label_style_mode: LabelStyleMode = "auto"
    dry_run: bool = False

    # Orthogonal Dimension 1 — Stars (xmp:Rating = Action Curation matching user's 1/2/3★ workflow)
    rating_best: int = 3       # 3★ = 动作精选最佳（每组动作挑出的最佳单张）
    rating_backup: int = 2     # 2★ = 焦稍软但动作可留 / 整组保底保留的 1 张
    rating_focus_ok: int = 1   # 1★ = 对焦不错但非同组最佳的备选帧
    rating_reject: int = 0     # 0★ = 未入选 / 淘汰

    # Orthogonal Dimension 2 — Colors (xmp:Label = Objective Technical Diagnosis, never duplicating stars!)
    color_sharp: str = "green"     # 绿 = 机身极锐且构图完整
    color_soft: str = "yellow"     # 黄 = 对焦临界 / 略软
    color_framing: str = "purple"  # 紫 = 切边爆框 / 飞机占比偏小
    color_blur: str = "red"        # 红 = 明显失焦 / 跑焦 / 无飞机
    color_vapor: str = "blue"      # 蓝 = 检测到机翼水汽涡 / 拉水汽

    @classmethod
    def from_preset(cls, preset: PresetName = "balanced", **overrides) -> "CullConfig":
        cfg = cls(preset=preset)
        if preset == "conservative":
            cfg.sharp_reject_threshold = 6.5
            cfg.sharp_borderline_threshold = 14.0
            cfg.min_span_ratio = 0.05
            cfg.min_area_ratio = 0.0012
            cfg.burst_keep_top_k = 2
            cfg.burst_rel_sharp_floor = 0.52
            cfg.conf_threshold = 0.15
        elif preset == "strict":
            cfg.sharp_reject_threshold = 15.0
            cfg.sharp_borderline_threshold = 26.0
            cfg.min_span_ratio = 0.11
            cfg.min_area_ratio = 0.0032
            cfg.burst_keep_top_k = 1
            cfg.burst_rel_sharp_floor = 0.75
            cfg.conf_threshold = 0.22
        else:
            # balanced defaults calibrated on real Sony A7V airshow data
            pass

        for key, value in overrides.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
        return cfg

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CullConfig":
        cfg = cls()
        # Backward compatibility for saved profiles using boolean overwrite_existing_xmp
        if "xmp_write_mode" not in data and "overwrite_existing_xmp" in data:
            cfg.xmp_write_mode = "overwrite" if data["overwrite_existing_xmp"] else "skip"
        for key, value in data.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
        return cfg


def default_profiles_path() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
    cfg_dir = base / "AeroCull"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    return cfg_dir / "profiles.json"


def load_saved_profiles(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    p = path or default_profiles_path()
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): v for k, v in raw.items() if isinstance(v, dict)}
    except Exception:
        pass
    return {}


def save_named_profile(
    name: str, cfg: CullConfig, path: Optional[Path] = None
) -> Dict[str, Dict[str, Any]]:
    p = path or default_profiles_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    profiles = load_saved_profiles(p)
    profiles[name] = cfg.to_dict()
    p.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
    return profiles


def delete_named_profile(
    name: str, path: Optional[Path] = None
) -> Dict[str, Dict[str, Any]]:
    p = path or default_profiles_path()
    profiles = load_saved_profiles(p)
    if name in profiles:
        del profiles[name]
        p.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
    return profiles

