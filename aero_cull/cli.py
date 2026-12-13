"""Command-line interface and Windows Explorer context menu registration for AeroCull."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .arw_reader import decode_arw_libraw_half, read_arw_preview_and_exif
from .cache import PhotoFeatures
from .config import (
    CullConfig,
    FRV_STYLE_DISPLAY_ZH,
    detect_frv_preferences,
    resolve_label_map,
)
from .detector import AirplaneDetector
from .focus_peaking import compute_aircraft_focus_peaking
from .framing import analyze_framing
from .personal_model import load_personal_model, train_personal_model_from_folder
from .pipeline import ProgressUpdate, rescore_from_cache, run_scan_pipeline
from .scorer import score_photos


def register_context_menu() -> str:
    """Register HKCU right-click menu on folders to launch AeroCull GUI (no admin needed)."""
    if sys.platform != "win32":
        raise RuntimeError("Windows context menu is only supported on Windows.")
    import winreg

    pythonw = Path(sys.executable).with_name("pythonw.exe")
    exe = str(pythonw if pythonw.exists() else Path(sys.executable))
    cmd = f'"{exe}" -m aero_cull.gui "%1"'

    for base_key in (
        r"Software\Classes\Directory\shell\AeroCull",
        r"Software\Classes\Directory\Background\shell\AeroCull",
    ):
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, base_key) as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, "用 AeroCull 初筛飞机照片 (.ARW)")
            winreg.SetValueEx(k, "Icon", 0, winreg.REG_SZ, exe)
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, base_key + r"\command") as ck:
            target = '"%V"' if "Background" in base_key else '"%1"'
            ck_cmd = f'"{exe}" -m aero_cull.gui {target}'
            winreg.SetValueEx(ck, "", 0, winreg.REG_SZ, ck_cmd)
    return cmd


def unregister_context_menu() -> None:
    """Remove AeroCull folder right-click menu entries from HKCU."""
    if sys.platform != "win32":
        return
    import winreg

    for base_key in (
        r"Software\Classes\Directory\shell\AeroCull",
        r"Software\Classes\Directory\Background\shell\AeroCull",
    ):
        for sub in (base_key + r"\command", base_key):
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)
            except OSError:
                pass


def _print_progress(upd: ProgressUpdate) -> None:
    if upd.stage == "analyze" and upd.total > 0:
        pct = 100.0 * upd.done / upd.total
        sys.stdout.write(
            f"\r[{pct:5.1f}%] {upd.message} | {upd.rate_fps:.1f} 张/秒 | 预计剩余 {upd.eta_sec:.0f}s   "
        )
        sys.stdout.flush()
    elif upd.stage == "write_xmp" and upd.total > 0:
        sys.stdout.write(f"\r{upd.message}   ")
        sys.stdout.flush()
    else:
        print(f"\n[{upd.stage}] {upd.message}")


def _build_config_from_args(args: argparse.Namespace) -> CullConfig:
    overrides = {}
    if getattr(args, "mode", None):
        overrides["decode_mode"] = args.mode
    if getattr(args, "allow_closeup", False):
        overrides["allow_closeup"] = True
    if getattr(args, "no_recursive", False):
        overrides["recursive"] = False
    if getattr(args, "xmp_mode", None):
        overrides["xmp_write_mode"] = args.xmp_mode
    elif getattr(args, "overwrite_existing", False):
        overrides["xmp_write_mode"] = "overwrite"
    if getattr(args, "no_burst_guarantee", False):
        overrides["guarantee_one_per_burst"] = False
    if getattr(args, "no_personal_model", False):
        overrides["use_personal_model"] = False
    if getattr(args, "no_vapor", False):
        overrides["enable_vapor_detection"] = False
    if getattr(args, "vapor_thresh", None) is not None:
        overrides["vapor_threshold"] = args.vapor_thresh
    if getattr(args, "dry_run", False):
        overrides["dry_run"] = True
    if getattr(args, "burst_gap", None) is not None:
        overrides["burst_gap_sec"] = args.burst_gap
    if getattr(args, "keep_top_k", None) is not None:
        overrides["burst_keep_top_k"] = args.keep_top_k
    if getattr(args, "min_span", None) is not None:
        overrides["min_span_ratio"] = args.min_span
    if getattr(args, "reject_thresh", None) is not None:
        overrides["sharp_reject_threshold"] = args.reject_thresh
    if getattr(args, "sharp_thresh", None) is not None:
        overrides["sharp_borderline_threshold"] = args.sharp_thresh
    if getattr(args, "label_style", None):
        overrides["label_style_mode"] = args.label_style
    if getattr(args, "model", None):
        overrides["model_name"] = args.model
    return CullConfig.from_preset(getattr(args, "preset", "balanced"), **overrides)


def _cmd_scan(args: argparse.Namespace) -> int:
    prefs = detect_frv_preferences()
    cfg = _build_config_from_args(args)
    label_map = resolve_label_map(cfg.label_style_mode, prefs)

    pm = load_personal_model() if cfg.use_personal_model else None
    print("=== AeroCull 飞机照片 .ARW 智能初筛 ===")
    print(f"目标目录: {Path(args.folder).resolve()}")
    xmp_mode_zh = {
        "skip": "跳过保护(默认)",
        "upgrade_only": "仅升星覆写(绝不降星)",
        "overwrite": "强制覆写星级与颜色",
    }.get(cfg.xmp_write_mode, cfg.xmp_write_mode)
    print(
        f"预设档位: {cfg.preset} | 解码模式: {cfg.decode_mode} | "
        f"单动作保底: {'开' if cfg.guarantee_one_per_burst else '关'} | "
        f"已有 .xmp: {xmp_mode_zh}"
    )
    if pm:
        print(f"个人打分模型: 已启用 (来自 {Path(pm.source_folder).name}, 正样本 {pm.n_positive}, CV AUC={pm.cv_auc:.3f})")
    print(
        f"星级(选片): {cfg.rating_best}★精选 / {cfg.rating_backup}★动作保底 / {cfg.rating_focus_ok}★对焦备选 / {cfg.rating_reject}★未选\n"
        f"颜色(诊断, {FRV_STYLE_DISPLAY_ZH.get(prefs.label_style_name, prefs.label_style_name)}): "
        f"锐利={label_map[cfg.color_sharp]} / 临界={label_map[cfg.color_soft]} / "
        f"构图={label_map[cfg.color_framing]} / 失焦={label_map[cfg.color_blur]}"
    )

    summary = run_scan_pipeline(
        folder=Path(args.folder),
        cfg=cfg,
        frv_prefs=prefs,
        progress_cb=_print_progress,
    )
    print("\n=== 初筛完成汇总 ===")
    print(f"总计 .ARW: {summary.total_files} (本次分析 {summary.analyzed_now}, 命中缓存 {summary.from_cache}, LibRaw 精算 {summary.stage2_refined})")
    print(
        f"  {cfg.rating_best}★ 精选: {summary.counts['best']} | "
        f"{cfg.rating_backup}★ 动作保底: {summary.counts['backup']} | "
        f"{cfg.rating_focus_ok}★ 对焦备选: {summary.counts['focus_ok']} | "
        f"{cfg.rating_reject}★ 未选: {summary.counts['reject']} | "
        f"水汽涡(蓝标): {summary.counts.get('vapor', 0)}"
    )
    print(
        f"  .xmp 写入: 新建 {summary.xmp_created}, 更新 {summary.xmp_updated}, "
        f"保护跳过 {summary.xmp_skipped}, 模拟 {summary.xmp_dry_run} | 耗时 {summary.elapsed_sec:.1f}s"
    )
    return 0


def _cmd_rescore(args: argparse.Namespace) -> int:
    prefs = detect_frv_preferences()
    cfg = _build_config_from_args(args)
    summary = rescore_from_cache(
        folder=Path(args.folder),
        cfg=cfg,
        frv_prefs=prefs,
        progress_cb=_print_progress,
    )
    print(
        f"\n重算完成 ({summary.elapsed_sec:.2f}s): "
        f"{cfg.rating_best}★精选={summary.counts['best']} | "
        f"{cfg.rating_backup}★保底={summary.counts['backup']} | "
        f"{cfg.rating_focus_ok}★备选={summary.counts['focus_ok']} | "
        f"{cfg.rating_reject}★未选={summary.counts['reject']} | "
        f"新建 {summary.xmp_created}, 更新 {summary.xmp_updated}, 保护跳过 {summary.xmp_skipped}"
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    prefs = detect_frv_preferences()
    model = train_personal_model_from_folder(
        folder=Path(args.folder),
        recursive=not getattr(args, "no_recursive", False),
        frv_prefs=prefs,
        burst_gap_sec=args.burst_gap or 1.5,
    )
    print(
        f"个人打分模型训练完成！来源: {model.source_folder}\n"
        f"有效训练样本: {model.n_total} (正样本 {model.n_positive} / 负样本 {model.n_negative}) | "
        f"5折交叉验证 AUC = {model.cv_auc:.4f}"
    )
    for name, w in sorted(zip(model.feature_names, model.weights), key=lambda x: abs(x[1]), reverse=True):
        print(f"  {name:20s}: {w:+.4f}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    p = Path(args.file).resolve()
    cfg = _build_config_from_args(args)
    img, meta = read_arw_preview_and_exif(p)
    if img is None:
        print(f"无法读取预览图: {p}")
        return 1

    det = AirplaneDetector(model_name=cfg.model_name, imgsz=cfg.imgsz, conf=cfg.conf_threshold)
    res = det.detect_batch([img])[0]

    print(f"文件: {p.name} ({meta.file_size / (1024*1024):.1f} MB)")
    print(
        f"相机: {meta.camera_model or 'Unknown'} | 预览尺寸: {meta.preview_width}x{meta.preview_height} | "
        f"焦距: {meta.focal_length_mm}mm | 快门: {meta.shutter_sec}s | ISO: {meta.iso}"
    )
    print(f"检测飞机: {res.has_airplane} (数量={res.aircraft_count}, 置信度={res.confidence:.3f})")

    feat = PhotoFeatures(
        path=str(p),
        folder=str(p.parent),
        filename=p.name,
        file_size=meta.file_size,
        mtime_ns=meta.mtime_ns,
        timestamp_ms=meta.timestamp_ms,
        preview_width=meta.preview_width,
        preview_height=meta.preview_height,
        has_airplane=res.has_airplane,
        aircraft_count=res.aircraft_count,
        confidence=res.confidence,
    )

    if res.has_airplane and res.primary_mask is not None:
        fm = analyze_framing(res.bbox_norm, res.primary_mask, border_margin=cfg.border_margin)
        feat.span_ratio = fm.span_ratio
        feat.area_ratio = fm.area_ratio
        feat.center_x = fm.center_x
        feat.center_y = fm.center_y
        feat.edge_contact_left = fm.edge_contact_left
        feat.edge_contact_right = fm.edge_contact_right
        feat.edge_contact_top = fm.edge_contact_top
        feat.edge_contact_bottom = fm.edge_contact_bottom

        s1 = compute_aircraft_focus_peaking(img, res.primary_mask, used_libraw=False)
        feat.s1_focus_score = s1.focus_score
        feat.s1_interior_peak = s1.interior_peak
        feat.s1_acutance_ratio = s1.acutance_ratio
        feat.s1_noise_floor = s1.noise_floor
        feat.s1_bg_peak = s1.bg_peak
        feat.s1_fg_bg_ratio = s1.fg_bg_ratio

        print(
            f"构图: 跨度={fm.span_ratio*100:.1f}%, 面积={fm.area_ratio*100:.2f}%, "
            f"触边={fm.clipped_edges(cfg.border_contact_min_ratio) or '无'}"
        )
        print(
            f"Stage 1 (内嵌预览): focus={s1.focus_score:.2f}, interior={s1.interior_peak:.2f}, "
            f"acutance={s1.acutance_ratio:.2f}, noise={s1.noise_floor:.2f}, bg={s1.bg_peak:.2f}, fg/bg={s1.fg_bg_ratio:.2f}"
        )

        if cfg.decode_mode == "libraw" or (
            cfg.decode_mode == "smart"
            and max(meta.preview_width, meta.preview_height) < cfg.preview_min_long_edge
        ):
            raw_img = decode_arw_libraw_half(p)
            if raw_img is not None:
                s2 = compute_aircraft_focus_peaking(raw_img, res.primary_mask, used_libraw=True)
                feat.has_stage2 = True
                feat.s2_focus_score = s2.focus_score
                feat.s2_interior_peak = s2.interior_peak
                feat.s2_acutance_ratio = s2.acutance_ratio
                feat.s2_noise_floor = s2.noise_floor
                feat.s2_bg_peak = s2.bg_peak
                feat.s2_fg_bg_ratio = s2.fg_bg_ratio
                feat.s2_long_edge = s2.source_long_edge
                print(
                    f"Stage 2 (LibRaw {raw_img.shape[1]}x{raw_img.shape[0]}): focus={s2.focus_score:.2f}, "
                    f"interior={s2.interior_peak:.2f}, acutance={s2.acutance_ratio:.2f}, "
                    f"noise={s2.noise_floor:.2f}, bg={s2.bg_peak:.2f}, fg/bg={s2.fg_bg_ratio:.2f}"
                )
        else:
            print(
                f"Stage 2 (LibRaw): 跳过（当前 {cfg.decode_mode} 模式，内嵌预览已达 "
                f"{meta.preview_width}x{meta.preview_height} 满血分辨率）"
            )

    dec = score_photos([feat], cfg)[feat.path]
    print(f"最终判定: {dec.rating}★ ({dec.color_key}) | {dec.reason}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aero-cull",
        description="AeroCull: 索尼 .ARW 航空摄影 AI 初筛与 FastRawViewer .xmp 联动工具",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--preset", choices=["conservative", "balanced", "strict"], default="balanced")
        p.add_argument("--mode", choices=["smart", "preview", "libraw"], default="smart")
        p.add_argument("--allow-closeup", action="store_true", help="特写模式：不因切边降级为 2★ 紫标")
        p.add_argument("--no-recursive", action="store_true", help="只扫描当前目录，不递归子文件夹")
        p.add_argument(
            "--xmp-mode",
            choices=["skip", "upgrade_only", "overwrite"],
            default=None,
            help="已有 .xmp 处理策略: skip(跳过保护, 默认) / upgrade_only(仅打更高星才覆写) / overwrite(强制覆写)",
        )
        p.add_argument("--overwrite-existing", action="store_true", help="等同于 --xmp-mode overwrite")
        p.add_argument("--no-burst-guarantee", action="store_true", help="关闭「每个动作保底至少保留 1 张」机制")
        p.add_argument("--no-personal-model", action="store_true", help="禁用个人打分模型，仅按光学规则排序")
        p.add_argument("--no-vapor", action="store_true", help="关闭机翼水汽涡语义检测")
        p.add_argument("--vapor-thresh", type=float, default=None, help="机翼水汽涡判定阈值 (25-85)")
        p.add_argument("--dry-run", action="store_true", help="仅分析与统计，不写入 .xmp 文件")
        p.add_argument("--burst-gap", type=float, default=None, help="连拍分组最大时间间隔（秒）")
        p.add_argument("--keep-top-k", type=int, default=None, help="每组连拍保留 5★ 绿标的张数")
        p.add_argument("--min-span", type=float, default=None, help="飞机最小跨度占比 (0.05-0.40)")
        p.add_argument("--reject-thresh", type=float, default=None, help="失焦淘汰锐度阈值")
        p.add_argument("--sharp-thresh", type=float, default=None, help="优选合焦锐度阈值")
        p.add_argument(
            "--label-style",
            choices=["auto", "lightroom_color", "adobe_bridge", "lightroom_review"],
            default="auto",
        )
        p.add_argument("--model", default="yolo11s-seg.pt", help="YOLO 分割权重名称")

    p_scan = sub.add_parser("scan", help="扫描目录中的 .ARW 并批量写入 FastRawViewer .xmp")
    p_scan.add_argument("folder", help="照片根目录")
    _add_common_flags(p_scan)
    p_scan.set_defaults(func=_cmd_scan)

    p_rescore = sub.add_parser("rescore", help="直接从本地缓存秒级重算并更新 .xmp")
    p_rescore.add_argument("folder", help="照片根目录")
    _add_common_flags(p_rescore)
    p_rescore.set_defaults(func=_cmd_rescore)

    p_inspect = sub.add_parser("inspect", help="单张 .ARW 深度诊断（查看预览、对焦峰值与判定详情）")
    p_inspect.add_argument("file", help="单个 .ARW 文件路径")
    _add_common_flags(p_inspect)
    p_inspect.set_defaults(func=_cmd_inspect)

    p_train = sub.add_parser("train", help="从你在 FastRawViewer 中已手工打星的目录训练个人打分模型")
    p_train.add_argument("folder", help="包含已打星 .xmp 与缓存特征的目录")
    p_train.add_argument("--no-recursive", action="store_true", help="不递归子文件夹")
    p_train.add_argument("--burst-gap", type=float, default=1.5, help="连拍分组最大时间间隔（秒）")
    p_train.set_defaults(func=_cmd_train)

    p_reg = sub.add_parser("register-menu", help="注册 Windows 文件夹右键菜单（无需管理员）")
    p_reg.set_defaults(func=lambda a: (print("已注册右键菜单:", register_context_menu()), 0)[1])

    p_unreg = sub.add_parser("unregister-menu", help="卸载 Windows 文件夹右键菜单")
    p_unreg.set_defaults(func=lambda a: (unregister_context_menu(), print("已卸载右键菜单"), 0)[1])

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
