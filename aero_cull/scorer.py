"""Orthogonal Star (Action Curation) x Color (Objective Diagnosis + Blue Wing Vapor) scoring engine.

Stars (xmp:Rating) encode action-level curation aligned with the photographer's FastRawViewer workflow:
  3★ = Best selected frame(s) of each action / burst
  2★ = Soft-focus action backup / guaranteed keeper when an action lacks razor-sharp shots
  1★ = Sharp focus alternative inside the same action (not the #1 frame)
  0★ = Unselected / rejected

Colors (xmp:Label) encode independent objective optical & framing diagnostics:
  Blue   = Wing-surface condensation vapor / LERX vortex detected (kept shots, 1-click filter in FRV!)
  Green  = Crisp focus & clean framing
  Yellow = Borderline / slightly soft focus (verify with FRV Focus Peaking)
  Purple = Clipped border (nose/tail/wingtip) or small aircraft span
  Red    = Out of focus / misfocused onto background / no aircraft
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .burst import BurstGroup, group_bursts
from .cache import PhotoFeatures
from .config import CullConfig
from .framing import FramingMetrics
from .personal_model import PersonalPreferenceModel, load_personal_model


@dataclass
class CullDecision:
    path: str
    rating: int  # 3 (action best), 2 (action backup / soft keeper), 1 (focus-ok alt), 0 (unselected)
    color_key: str  # 'blue' (vapor), 'green' (sharp), 'yellow' (soft), 'purple' (framing), 'red' (blur)
    tier: str  # 'best' (3★), 'backup' (2★), 'focus_ok' (1★), 'reject' (0★)
    diag: str  # 'sharp', 'soft', 'framing', 'blur'
    reason: str
    burst_id: int
    burst_size: int
    burst_rank: int  # 1-based rank within burst (0 if no aircraft)
    focus_score: float
    quality_score: float = 0.0
    has_vapor: bool = False
    vapor_score: float = 0.0


def _framing_from_features(f: PhotoFeatures) -> FramingMetrics:
    return FramingMetrics(
        span_ratio=f.span_ratio,
        area_ratio=f.area_ratio,
        center_x=f.center_x,
        center_y=f.center_y,
        edge_contact_left=f.edge_contact_left,
        edge_contact_right=f.edge_contact_right,
        edge_contact_top=f.edge_contact_top,
        edge_contact_bottom=f.edge_contact_bottom,
    )


def _has_wing_vapor(f: PhotoFeatures, cfg: CullConfig) -> bool:
    return bool(
        cfg.enable_vapor_detection
        and f.has_airplane
        and f.vapor_score >= cfg.vapor_threshold
    )


def _effective_focus(f: PhotoFeatures, has_vapor: bool, cfg: CullConfig) -> float:
    """Use P98 exposed-structure focus when wing condensation fog veils interior wing panels."""
    base = f.active_focus_score
    if has_vapor and cfg.vapor_focus_compensation:
        # Nose cone, canopy frame, intakes, and tailfins remain razor-sharp even under thick wing mist
        exposed = f.active_exposed_focus * 0.92
        return max(base, exposed)
    return base


def _is_misfocused_to_bg(f: PhotoFeatures, eff_focus: float, cfg: CullConfig) -> bool:
    fg_bg = eff_focus / max(f.active_bg_peak, 1.0)
    return (
        f.active_bg_peak >= cfg.bg_min_energy_for_misfocus
        and fg_bg < cfg.bg_misfocus_ratio
        and eff_focus < cfg.sharp_borderline_threshold * 1.15
    )


def _diagnose_color(
    f: PhotoFeatures, eff_focus: float, has_vapor: bool, cfg: CullConfig
) -> Tuple[str, str, str]:
    """Compute objective optical & framing diagnostic independently of star rating."""
    if not f.has_airplane:
        return "blur", cfg.color_blur, "未检测到飞机"

    if _is_misfocused_to_bg(f, eff_focus, cfg):
        return (
            "blur",
            cfg.color_blur,
            f"跑焦到背景(机身 {eff_focus:.1f} vs 背景 {f.active_bg_peak:.1f})",
        )

    # Slight floor cushion (0.85x) for vapor shots since thick condensation softens wing contrast
    reject_floor = (
        cfg.sharp_reject_threshold * 0.85
        if (has_vapor and cfg.vapor_focus_compensation)
        else cfg.sharp_reject_threshold
    )
    if eff_focus < reject_floor:
        return "blur", cfg.color_blur, f"焦偏软(锐度 {eff_focus:.1f})"

    fm = _framing_from_features(f)
    clipped = [] if cfg.allow_closeup else fm.clipped_edges(cfg.border_contact_min_ratio)
    too_small = fm.is_too_small(cfg.min_span_ratio, cfg.min_area_ratio)
    if clipped or too_small:
        parts = []
        if clipped:
            parts.append("切边(" + ",".join(clipped) + ")")
        if too_small:
            parts.append(f"偏小({fm.span_ratio * 100:.1f}%)")
        return "framing", cfg.color_framing, "+".join(parts)

    sharp_floor = (
        cfg.sharp_borderline_threshold * 0.88
        if (has_vapor and cfg.vapor_focus_compensation)
        else cfg.sharp_borderline_threshold
    )
    if eff_focus < sharp_floor:
        return "soft", cfg.color_soft, f"临界对焦(锐度 {eff_focus:.1f})"

    return "sharp", cfg.color_sharp, f"合焦锐利(锐度 {eff_focus:.1f})"


def _compute_action_quality(
    f: PhotoFeatures,
    eff_focus: float,
    diag: str,
    has_vapor: bool,
    burst_best_focus: float,
    cfg: CullConfig,
    personal_model: Optional[PersonalPreferenceModel],
) -> float:
    """Rank frames inside an action using interior detail, focus, framing, vapor boost & personal preference."""
    if not f.has_airplane:
        return -1.0

    interior = f.s2_interior_peak if f.has_stage2 else f.s1_interior_peak
    if has_vapor and cfg.vapor_focus_compensation:
        # Don't let soft condensation fog on wing interior drag down quality vs exposed sharp parts
        interior = max(interior, eff_focus * 0.65)
    optical = 0.45 * eff_focus + 0.55 * (interior * 1.4)

    framing_mult = 1.0
    if diag == "framing":
        fm = _framing_from_features(f)
        clipped = [] if cfg.allow_closeup else fm.clipped_edges(cfg.border_contact_min_ratio)
        framing_mult = 0.72 if clipped else 0.85
    elif diag == "blur":
        framing_mult = 0.65

    formation_bonus = 1.0 + 0.05 * min(max(0, f.aircraft_count - 1), 4)
    vapor_bonus = (1.0 + max(0.0, cfg.vapor_quality_boost)) if has_vapor else 1.0
    base_score = optical * framing_mult * formation_bonus * vapor_bonus

    if cfg.use_personal_model and personal_model is not None and personal_model.is_valid:
        prob = personal_model.predict_prob(f, burst_best_focus)
        w = max(0.0, min(0.8, cfg.personal_model_weight))
        pref_mult = (1.0 - w) + (2.0 * w) * prob
        return round(base_score * pref_mult, 3)

    return round(base_score, 3)


def _finalize_color_and_reason(
    base_color: str,
    base_reason: str,
    rating: int,
    has_vapor: bool,
    vapor_score: float,
    cfg: CullConfig,
) -> Tuple[str, str]:
    """Promote kept vapor shots to Blue color label for 1-click filtering in FastRawViewer."""
    if not has_vapor:
        return base_color, base_reason
    vap_prefix = f"水汽涡({vapor_score:.0f}) · "
    if cfg.vapor_tag_blue and rating >= 1:
        return cfg.color_vapor, vap_prefix + base_reason
    return base_color, vap_prefix + base_reason


def score_photos(
    photos: List[PhotoFeatures],
    cfg: CullConfig,
    personal_model: Optional[PersonalPreferenceModel] = None,
) -> Dict[str, CullDecision]:
    """Assign orthogonal Stars (0/1/2/3★) and Colors (Blue/Green/Yellow/Purple/Red) per action/burst."""
    model = personal_model
    if model is None and cfg.use_personal_model:
        model = load_personal_model()

    groups = group_bursts(photos, burst_gap_sec=cfg.burst_gap_sec)
    decisions: Dict[str, CullDecision] = {}

    for group in groups:
        _score_burst_group(group, cfg, model, decisions)

    return decisions


def _score_burst_group(
    group: BurstGroup,
    cfg: CullConfig,
    personal_model: Optional[PersonalPreferenceModel],
    out: Dict[str, CullDecision],
) -> None:
    burst_size = len(group.members)
    plane_members = [f for f in group.members if f.has_airplane]
    no_plane_members = [f for f in group.members if not f.has_airplane]

    for f in no_plane_members:
        out[f.path] = CullDecision(
            path=f.path,
            rating=cfg.rating_reject,
            color_key=cfg.color_blur,
            tier="reject",
            diag="blur",
            reason="未检测到飞机主体",
            burst_id=group.burst_id,
            burst_size=burst_size,
            burst_rank=0,
            focus_score=0.0,
            quality_score=-1.0,
            has_vapor=False,
            vapor_score=0.0,
        )

    if not plane_members:
        return

    # Precompute effective focus (with vapor compensation) for each member
    eff_map: Dict[str, Tuple[float, bool]] = {}
    for f in plane_members:
        hv = _has_wing_vapor(f, cfg)
        eff_map[f.path] = (_effective_focus(f, hv, cfg), hv)

    burst_best_focus = max((eff_map[f.path][0] for f in plane_members), default=1.0)

    enriched: List[Tuple[PhotoFeatures, float, bool, str, str, str, float]] = []
    for f in plane_members:
        eff_f, hv = eff_map[f.path]
        diag, color_key, diag_note = _diagnose_color(f, eff_f, hv, cfg)
        q = _compute_action_quality(f, eff_f, diag, hv, burst_best_focus, cfg, personal_model)
        enriched.append((f, eff_f, hv, diag, color_key, diag_note, q))

    ranked = sorted(enriched, key=lambda x: x[6], reverse=True)
    rank_map = {item[0].path: idx for idx, item in enumerate(ranked, start=1)}

    sharp_clean = [it for it in ranked if it[3] == "sharp"]
    sharp_any = [
        it
        for it in ranked
        if it[1]
        >= (
            cfg.sharp_borderline_threshold * 0.88
            if (it[2] and cfg.vapor_focus_compensation)
            else cfg.sharp_borderline_threshold
        )
        and not _is_misfocused_to_bg(it[0], it[1], cfg)
    ]

    if sharp_any:
        winner_pool = sharp_clean if sharp_clean else sharp_any
        kept_best: List[PhotoFeatures] = []
        best_paths = set()

        for f, eff_f, hv, diag, color_key, diag_note, q in winner_pool:
            is_top_k = len(kept_best) < max(1, cfg.burst_keep_top_k)
            rel_focus = eff_f / max(burst_best_focus, 1e-6)
            is_distinct_pose = (
                not is_top_k
                and rel_focus >= 0.92
                and _moved_significantly(f, kept_best, cfg.burst_pose_diff_keep)
            )
            if is_top_k or is_distinct_pose:
                kept_best.append(f)
                best_paths.add(f.path)
                tag = "动作精选" if burst_size > 1 else "单张精选"
                if is_distinct_pose:
                    tag = "连拍姿态变化精选"
                col, rsn = _finalize_color_and_reason(
                    color_key,
                    f"{tag} · {diag_note} (组内 {rank_map[f.path]}/{burst_size})",
                    cfg.rating_best,
                    hv,
                    f.vapor_score,
                    cfg,
                )
                out[f.path] = CullDecision(
                    path=f.path,
                    rating=cfg.rating_best,
                    color_key=col,
                    tier="best",
                    diag=diag,
                    reason=rsn,
                    burst_id=group.burst_id,
                    burst_size=burst_size,
                    burst_rank=rank_map[f.path],
                    focus_score=round(eff_f, 1),
                    quality_score=q,
                    has_vapor=hv,
                    vapor_score=f.vapor_score,
                )

        for f, eff_f, hv, diag, color_key, diag_note, q in ranked:
            if f.path in best_paths:
                continue
            rel_focus = eff_f / max(burst_best_focus, 1e-6)
            reject_floor = (
                cfg.sharp_reject_threshold * 0.85
                if (hv and cfg.vapor_focus_compensation)
                else cfg.sharp_reject_threshold
            )
            if (
                eff_f >= reject_floor
                and not _is_misfocused_to_bg(f, eff_f, cfg)
                and (
                    eff_f >= cfg.sharp_borderline_threshold
                    or rel_focus >= cfg.burst_rel_sharp_floor
                    or hv
                )
            ):
                col, rsn = _finalize_color_and_reason(
                    color_key,
                    f"对焦不错备选 · {diag_note} (组内 {rank_map[f.path]}/{burst_size})",
                    cfg.rating_focus_ok,
                    hv,
                    f.vapor_score,
                    cfg,
                )
                out[f.path] = CullDecision(
                    path=f.path,
                    rating=cfg.rating_focus_ok,
                    color_key=col,
                    tier="focus_ok",
                    diag=diag,
                    reason=rsn,
                    burst_id=group.burst_id,
                    burst_size=burst_size,
                    burst_rank=rank_map[f.path],
                    focus_score=round(eff_f, 1),
                    quality_score=q,
                    has_vapor=hv,
                    vapor_score=f.vapor_score,
                )
            else:
                col, rsn = _finalize_color_and_reason(
                    color_key,
                    f"未入选 · {diag_note} (组内 {rank_map[f.path]}/{burst_size})",
                    cfg.rating_reject,
                    hv,
                    f.vapor_score,
                    cfg,
                )
                out[f.path] = CullDecision(
                    path=f.path,
                    rating=cfg.rating_reject,
                    color_key=col,
                    tier="reject",
                    diag=diag,
                    reason=rsn,
                    burst_id=group.burst_id,
                    burst_size=burst_size,
                    burst_rank=rank_map[f.path],
                    focus_score=round(eff_f, 1),
                    quality_score=q,
                    has_vapor=hv,
                    vapor_score=f.vapor_score,
                )
        return

    # Soft action: apply burst guarantee (keep at least 1 best frame as 2★)
    guaranteed_path: Optional[str] = None
    if cfg.guarantee_one_per_burst:
        top_f, top_eff, top_hv, top_diag, top_color, top_note, top_q = ranked[0]
        if top_eff >= cfg.guarantee_min_focus:
            guaranteed_path = top_f.path
            col, rsn = _finalize_color_and_reason(
                top_color,
                f"动作保底留1张 · {top_note} (组内 1/{burst_size})",
                cfg.rating_backup,
                top_hv,
                top_f.vapor_score,
                cfg,
            )
            out[top_f.path] = CullDecision(
                path=top_f.path,
                rating=cfg.rating_backup,
                color_key=col,
                tier="backup",
                diag=top_diag,
                reason=rsn,
                burst_id=group.burst_id,
                burst_size=burst_size,
                burst_rank=1,
                focus_score=round(top_eff, 1),
                quality_score=top_q,
                has_vapor=top_hv,
                vapor_score=top_f.vapor_score,
            )

    for f, eff_f, hv, diag, color_key, diag_note, q in ranked:
        if f.path == guaranteed_path:
            continue
        rel_focus = eff_f / max(burst_best_focus, 1e-6)
        reject_floor = (
            cfg.sharp_reject_threshold * 0.85
            if (hv and cfg.vapor_focus_compensation)
            else cfg.sharp_reject_threshold
        )
        if (
            eff_f >= reject_floor
            and not _is_misfocused_to_bg(f, eff_f, cfg)
            and rel_focus >= cfg.burst_rel_sharp_floor
        ):
            col, rsn = _finalize_color_and_reason(
                color_key,
                f"临界备选 · {diag_note} (组内 {rank_map[f.path]}/{burst_size})",
                cfg.rating_focus_ok,
                hv,
                f.vapor_score,
                cfg,
            )
            out[f.path] = CullDecision(
                path=f.path,
                rating=cfg.rating_focus_ok,
                color_key=col,
                tier="focus_ok",
                diag=diag,
                reason=rsn,
                burst_id=group.burst_id,
                burst_size=burst_size,
                burst_rank=rank_map[f.path],
                focus_score=round(eff_f, 1),
                quality_score=q,
                has_vapor=hv,
                vapor_score=f.vapor_score,
            )
        else:
            col, rsn = _finalize_color_and_reason(
                color_key,
                f"未入选 · {diag_note} (组内 {rank_map[f.path]}/{burst_size})",
                cfg.rating_reject,
                hv,
                f.vapor_score,
                cfg,
            )
            out[f.path] = CullDecision(
                path=f.path,
                rating=cfg.rating_reject,
                color_key=col,
                tier="reject",
                diag=diag,
                reason=rsn,
                burst_id=group.burst_id,
                burst_size=burst_size,
                burst_rank=rank_map[f.path],
                focus_score=round(eff_f, 1),
                quality_score=q,
                has_vapor=hv,
                vapor_score=f.vapor_score,
            )


def _moved_significantly(
    cand: PhotoFeatures, kept: List[PhotoFeatures], threshold: float
) -> bool:
    for ref in kept:
        pos_diff = ((cand.center_x - ref.center_x) ** 2 + (cand.center_y - ref.center_y) ** 2) ** 0.5
        size_diff = abs(cand.span_ratio - ref.span_ratio)
        if pos_diff < threshold and size_diff < threshold * 0.75:
            return False
    return True
