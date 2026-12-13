"""AeroCull Studio — Neutral-darkroom PySide6 workbench for Sony .ARW aviation culling."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import threading
from typing import Dict, List, Optional

import cv2
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QObject, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableView,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .arw_reader import read_arw_preview_and_exif
from .cache import FeatureCache, PhotoFeatures
from .cli import register_context_menu, unregister_context_menu
from .config import (
    CullConfig,
    FRV_STYLE_DISPLAY_ZH,
    delete_named_profile,
    detect_frv_preferences,
    load_saved_profiles,
    resolve_label_map,
    save_named_profile,
)
from .personal_model import (
    PersonalPreferenceModel,
    load_personal_model,
    train_personal_model_from_folder,
)
from .pipeline import ProgressUpdate, RunSummary, rescore_from_cache, run_scan_pipeline
from .scorer import CullDecision, score_photos
from .xmp_writer import ExistingXMPState, read_xmp_state

# ---------------------------------------------------------------------------
# Design Tokens: Neutral Optical Darkroom + Aviation Instrument Warm Amber
# ---------------------------------------------------------------------------
COLOR_CHOICES = [
    ("绿色 (Green)", "green"),
    ("黄色 (Yellow)", "yellow"),
    ("紫色 (Purple)", "purple"),
    ("蓝色 (Blue)", "blue"),
    ("红色 (Red)", "red"),
]

TIER_HEX = {
    "green": "#34C77B",
    "yellow": "#E5A93B",
    "purple": "#A78BFA",
    "blue": "#5B9CF6",
    "red": "#E05A5A",
}

DARKROOM_QSS = """
QMainWindow {
    background-color: #121214;
    color: #ECECEF;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QWidget {
    background-color: transparent;
    color: #ECECEF;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QWidget#centralRoot, QWidget#leftStage {
    background-color: #121214;
}
QLabel {
    background-color: transparent;
}

/* Panels & structural surfaces */
QFrame#topBar, QFrame#bottomBar {
    background-color: #18181C;
    border: none;
}
QFrame#topBar {
    border-bottom: 1px solid #2A2A31;
}
QFrame#bottomBar {
    border-top: 1px solid #2A2A31;
}
QFrame#inspectorPane {
    background-color: #17171B;
    border-left: 1px solid #2A2A31;
}
QFrame#telemetryStrip {
    background-color: #17171B;
    border: 1px solid #28282F;
    border-radius: 6px;
}
QFrame#previewFrame {
    background-color: #0E0E10;
    border: 1px solid #27272E;
    border-radius: 6px;
}
QFrame#dividerLine {
    background-color: #27272E;
    max-height: 1px;
    min-height: 1px;
}

/* Form controls */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #202026;
    border: 1px solid #31313A;
    border-radius: 5px;
    padding: 5px 8px;
    color: #F2F2F5;
    selection-background-color: #E5A93B;
    selection-color: #121214;
}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: #464652;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #E5A93B;
    background-color: #24242B;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background-color: #1E1E24;
    border: 1px solid #353540;
    selection-background-color: #2F2B22;
    selection-color: #F6CF7A;
    outline: none;
}

QCheckBox {
    spacing: 8px;
    color: #D8D8DF;
    background-color: transparent;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #454552;
    background-color: #1D1D23;
}
QCheckBox::indicator:hover {
    border-color: #888896;
}
QCheckBox::indicator:checked {
    background-color: #E5A93B;
    border: 2px solid #F7D488;
}

/* Precision instrument sliders */
QSlider::groove:horizontal {
    height: 4px;
    background: #2C2C34;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #C99232;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #F2F2F5;
    border: 2px solid #E5A93B;
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::handle:horizontal:hover {
    background: #FFFFFF;
}

/* Buttons: unified vocabulary */
QPushButton {
    background-color: #232329;
    border: 1px solid #353540;
    border-radius: 5px;
    padding: 6px 12px;
    color: #E8E8EE;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2C2C34;
    border-color: #4A4A57;
}
QPushButton:pressed {
    background-color: #1E1E24;
}
QPushButton:disabled {
    background-color: #19191E;
    color: #5C5C68;
    border-color: #25252C;
}
QPushButton#primaryBtn {
    background-color: #E5A93B;
    border: 1px solid #F0BA54;
    color: #14120E;
    font-weight: 700;
    padding: 7px 16px;
}
QPushButton#primaryBtn:hover {
    background-color: #F0B64A;
}
QPushButton#primaryBtn:disabled {
    background-color: #3A3224;
    border-color: #463B28;
    color: #7E725E;
}
QPushButton#secondaryActionBtn {
    background-color: #222925;
    border: 1px solid #334C3E;
    color: #A7E3C1;
    font-weight: 600;
    padding: 7px 14px;
}
QPushButton#secondaryActionBtn:hover {
    background-color: #28332D;
    border-color: #3E634E;
}
QPushButton#dangerBtn {
    background-color: #331F21;
    border: 1px solid #633438;
    color: #F3A6A6;
    font-weight: 600;
}
QPushButton#dangerBtn:hover {
    background-color: #422629;
}

/* Segmented navigation buttons */
QPushButton.segBtn {
    background-color: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 7px 10px;
    color: #8E8E9B;
    font-weight: 600;
    font-size: 12px;
}
QPushButton.segBtn:hover {
    color: #D8D8DF;
}
QPushButton.segBtn:checked {
    color: #F3C468;
    border-bottom: 2px solid #E5A93B;
}

/* Tier filter pills */
QPushButton.tierPill {
    background-color: #1D1D22;
    border: 1px solid #2D2D36;
    border-radius: 13px;
    padding: 4px 11px;
    color: #B4B4C0;
    font-size: 12px;
    font-weight: 500;
}
QPushButton.tierPill:hover {
    border-color: #484856;
    color: #ECECEF;
}
QPushButton.tierPill:checked {
    background-color: #2A261E;
    border-color: #C99232;
    color: #F7D894;
    font-weight: 600;
}

/* Table & Log */
QTableView {
    background-color: #141418;
    alternate-background-color: #18181D;
    border: 1px solid #27272E;
    border-radius: 6px;
    gridline-color: #212128;
    selection-background-color: #2B261C;
    selection-color: #F6F6F8;
    outline: none;
}
QTableView::item {
    padding: 4px 6px;
}
QHeaderView::section {
    background-color: #1A1A20;
    color: #9A9AA6;
    padding: 6px 8px;
    border: none;
    border-right: 1px solid #25252D;
    border-bottom: 1px solid #2A2A32;
    font-weight: 600;
    font-size: 12px;
}
QTextEdit {
    background-color: #101013;
    border: 1px solid #26262E;
    border-radius: 6px;
    color: #A2A2AE;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 12px;
    padding: 6px;
}

/* Progress bar */
QProgressBar {
    background-color: #202026;
    border: 1px solid #2F2F38;
    border-radius: 4px;
    text-align: center;
    height: 16px;
    color: #F0F0F4;
    font-size: 11px;
    font-weight: 600;
}
QProgressBar::chunk {
    background-color: #D49A34;
    border-radius: 3px;
}

/* Subtle darkroom scrollbars */
QScrollArea {
    border: none;
    background-color: transparent;
}
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #34343E;
    min-height: 28px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #4A4A58;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QScrollBar:horizontal {
    background: transparent;
    height: 8px;
    margin: 2px;
}
QScrollBar::handle:horizontal {
    background: #34343E;
    min-width: 28px;
    border-radius: 4px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}
QSplitter::handle {
    background-color: #222229;
}
"""


class WorkerSignals(QObject):
    progress = Signal(object)
    finished = Signal(object)
    error = Signal(str)
    thumb_ready = Signal(str, object)
    xmp_states_ready = Signal(int, object)


class ProportionBar(QWidget):
    """Razor-sharp segmented horizontal proportion bar for the 4 culling tiers."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(8)
        self._segments: List[tuple[int, str]] = []

    def set_segments(self, segments: List[tuple[int, str]]) -> None:
        self._segments = segments
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = float(self.width())
        h = float(self.height())
        r = h / 2.0

        bg_path = QPainterPath()
        bg_path.addRoundedRect(QRectF(0, 0, w, h), r, r)
        painter.fillPath(bg_path, QColor("#24242C"))

        total = sum(cnt for cnt, _ in self._segments)
        if total <= 0:
            return

        painter.setClipPath(bg_path)
        active = [(cnt, col) for cnt, col in self._segments if cnt > 0]
        gap = 2.0
        usable_w = max(1.0, w - gap * max(0, len(active) - 1))
        x = 0.0
        for idx, (cnt, hex_col) in enumerate(active):
            seg_w = (usable_w * cnt / total) if idx < len(active) - 1 else max(0.0, w - x)
            painter.fillRect(QRectF(x, 0, max(2.0, seg_w), h), QColor(hex_col))
            x += seg_w + gap


class PhotoTableModel(QAbstractTableModel):
    """Virtual high-performance table model (instant filter & sort for 10,000+ RAWs without UI freeze)."""

    HEADERS = ["文件名", "星级", "标签", "连拍", "锐度", "跨度", "判定说明"]

    def __init__(self) -> None:
        super().__init__()
        # Each row: (fname, rating, label_text, color_hex, burst_id, burst_rank, burst_size,
        #            focus, span_pct, reason, path, star_display, star_flag, star_tip)
        self._rows: List[tuple] = []
        self._mono_font = QFont("Cascadia Mono", 9)
        self._color_cache: Dict[str, QColor] = {k: QColor(v) for k, v in TIER_HEX.items()}
        self._star_flag_colors: Dict[str, QColor] = {
            "manual": QColor("#F3C468"),
            "skip": QColor("#7AA8E8"),
            "stale": QColor("#9AA0B2"),
        }
        self._sort_col: int = 0
        self._sort_order: Qt.SortOrder = Qt.SortOrder.AscendingOrder

    def set_rows(self, rows: List[tuple]) -> None:
        self.beginResetModel()
        self._rows = rows
        self._apply_sort_in_place()
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.HEADERS)

    def path_at(self, row: int) -> Optional[str]:
        if 0 <= row < len(self._rows):
            return self._rows[row][10]
        return None

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            if 0 <= section < len(self.HEADERS):
                return self.HEADERS[section]
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row = self._rows[index.row()]
        col = index.column()

        if role == Qt.ItemDataRole.DisplayRole:
            if col == 0:
                return row[0]
            if col == 1:
                return row[11]
            if col == 2:
                return row[2]
            if col == 3:
                return f"#{row[4]} {row[5]}/{row[6]}" if row[6] > 1 else f"#{row[4]}"
            if col == 4:
                return f"{row[7]:.1f}"
            if col == 5:
                return f"{row[8]:.1f}%" if row[8] >= 0 else "-"
            if col == 6:
                return row[9]
        elif role == Qt.ItemDataRole.ForegroundRole:
            if col == 2:
                return self._color_cache.get(row[3])
            if col == 1 and row[12]:
                return self._star_flag_colors.get(row[12])
        elif role == Qt.ItemDataRole.ToolTipRole:
            if col == 1 and row[13]:
                return row[13]
        elif role == Qt.ItemDataRole.FontRole and col in (0, 1, 3, 4, 5):
            return self._mono_font
        elif role == Qt.ItemDataRole.TextAlignmentRole:
            if col in (1, 2, 3):
                return int(Qt.AlignmentFlag.AlignCenter)
            if col in (4, 5):
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        elif role == Qt.ItemDataRole.UserRole:
            return row[10]
        return None

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        self._sort_col = column
        self._sort_order = order
        if not self._rows:
            return
        self.layoutAboutToBeChanged.emit()
        self._apply_sort_in_place()
        self.layoutChanged.emit()

    def _apply_sort_in_place(self) -> None:
        rev = self._sort_order == Qt.SortOrder.DescendingOrder
        col = self._sort_col
        if col == 0:
            self._rows.sort(key=lambda r: r[0].lower(), reverse=rev)
        elif col == 1:
            self._rows.sort(key=lambda r: (r[1], r[7]), reverse=rev)
        elif col == 2:
            self._rows.sort(key=lambda r: r[2], reverse=rev)
        elif col == 3:
            self._rows.sort(key=lambda r: (r[4], r[5]), reverse=rev)
        elif col == 4:
            self._rows.sort(key=lambda r: r[7], reverse=rev)
        elif col == 5:
            self._rows.sort(key=lambda r: r[8], reverse=rev)
        elif col == 6:
            self._rows.sort(key=lambda r: r[9], reverse=rev)


class ParamRow(QWidget):
    """Clean darkroom inspector parameter block: title + live readout + horizontal slider."""

    valueChanged = Signal(float)

    def __init__(
        self,
        title: str,
        hint: str,
        minimum: float,
        maximum: float,
        step: float,
        decimals: int = 1,
        suffix: str = "",
        is_int: bool = False,
    ) -> None:
        super().__init__()
        self._is_int = is_int
        self._scale = 1 if is_int else int(round(1.0 / step))
        self._syncing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 8)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(title)
        lbl.setStyleSheet("color: #E2E2E8; font-weight: 500;")
        lbl.setToolTip(hint)

        if is_int:
            self.spin = QSpinBox()
            self.spin.setRange(int(minimum), int(maximum))
            self.spin.setSingleStep(max(1, int(step)))
        else:
            self.spin = QDoubleSpinBox()
            self.spin.setRange(minimum, maximum)
            self.spin.setSingleStep(step)
            self.spin.setDecimals(decimals)

        if suffix:
            self.spin.setSuffix(suffix)
        self.spin.setFixedWidth(84)
        self.spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.spin.setStyleSheet(
            "font-family: 'Cascadia Mono', 'Consolas', monospace; font-size: 12px;"
        )
        self.spin.setToolTip(hint)

        top.addWidget(lbl, 1)
        top.addWidget(self.spin)
        layout.addLayout(top)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(int(round(minimum * self._scale)), int(round(maximum * self._scale)))
        self.slider.setSingleStep(1)
        self.slider.setToolTip(hint)
        layout.addWidget(self.slider)

        if hint:
            desc = QLabel(hint)
            desc.setWordWrap(True)
            desc.setStyleSheet("color: #7D7D8A; font-size: 11px;")
            layout.addWidget(desc)

        self.slider.valueChanged.connect(self._on_slider)
        self.spin.valueChanged.connect(self._on_spin)

    def _on_slider(self, sval: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        val = int(sval) if self._is_int else sval / float(self._scale)
        self.spin.setValue(val)
        self._syncing = False
        self.valueChanged.emit(float(val))

    def _on_spin(self, val) -> None:
        if self._syncing:
            return
        self._syncing = True
        self.slider.setValue(int(round(float(val) * self._scale)))
        self._syncing = False
        self.valueChanged.emit(float(val))

    def value(self) -> float:
        return float(self.spin.value())

    def int_value(self) -> int:
        return int(round(float(self.spin.value())))

    def setValue(self, val: float) -> None:
        self._syncing = True
        if self._is_int:
            iv = int(round(val))
            self.spin.setValue(iv)
            self.slider.setValue(iv)
        else:
            self.spin.setValue(float(val))
            self.slider.setValue(int(round(float(val) * self._scale)))
        self._syncing = False


def _section_heading(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(
        "color: #F2F2F5; font-size: 13px; font-weight: 700; padding-top: 8px; padding-bottom: 2px;"
    )
    return lbl


def _dot_icon(hex_color: str, size: int = 8) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(hex_color))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(1, 1, size - 2, size - 2)
    p.end()
    return QIcon(pix)


def _hairline() -> QFrame:
    line = QFrame()
    line.setObjectName("dividerLine")
    return line


class AeroCullWindow(QMainWindow):
    def __init__(self, initial_folder: Optional[str] = None) -> None:
        super().__init__()
        self.setWindowTitle("AeroCull — 索尼 .ARW 航空摄影初筛工作台")
        self.setMinimumSize(1160, 760)
        self.resize(1280, 820)
        self.setAcceptDrops(True)

        self.frv_prefs = detect_frv_preferences()
        self._saved_profiles: Dict[str, Dict] = load_saved_profiles()
        self._personal_model: Optional[PersonalPreferenceModel] = load_personal_model()
        self._cached_features: List[PhotoFeatures] = []
        self._feat_map: Dict[str, PhotoFeatures] = {}
        self._current_decisions: Dict[str, CullDecision] = {}
        self._disk_xmp_states: Dict[str, ExistingXMPState] = {}
        self._xmp_scan_req_id: int = 0
        self._active_tier_filter: str = "all"
        self._loading_config = False
        self._cancel_event: Optional[threading.Event] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._thumb_req_id: int = 0
        self._pending_thumb_path: Optional[str] = None

        self._signals = WorkerSignals()
        self._signals.progress.connect(self._on_progress)
        self._signals.finished.connect(self._on_finished)
        self._signals.error.connect(self._on_error)
        self._signals.thumb_ready.connect(self._on_thumb_ready)
        self._signals.xmp_states_ready.connect(self._on_xmp_states_ready)

        self._live_preview_timer = QTimer(self)
        self._live_preview_timer.setSingleShot(True)
        self._live_preview_timer.setInterval(75)
        self._live_preview_timer.timeout.connect(self._run_live_preview_rescore)

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(120)
        self._search_timer.timeout.connect(self._populate_results_table)

        self._thumb_timer = QTimer(self)
        self._thumb_timer.setSingleShot(True)
        self._thumb_timer.setInterval(50)
        self._thumb_timer.timeout.connect(self._dispatch_thumb_load)

        self._build_ui()
        self._apply_config_to_widgets(CullConfig.from_preset("balanced"))
        self._refresh_profile_combo()
        self._refresh_frv_banner()

        if initial_folder:
            self.folder_edit.setText(str(Path(initial_folder).resolve()))
            self._try_load_cached_features(silent=True)

    # ------------------------------------------------------------------
    # Layout: Top Command Bar + Split Darkroom Stage / Right Inspector + Bottom Footer
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("centralRoot")
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_top_bar())

        # Main horizontal splitter: Left Workspace (~66%) | Right Parameter Inspector (~34%)
        main_split = QSplitter(Qt.Orientation.Horizontal)
        main_split.setHandleWidth(1)
        main_split.addWidget(self._build_left_stage())
        main_split.addWidget(self._build_right_inspector())
        main_split.setStretchFactor(0, 1)
        main_split.setStretchFactor(1, 0)
        main_split.setSizes([860, 400])
        outer.addWidget(main_split, 1)

        outer.addWidget(self._build_bottom_bar())

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("topBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(10)

        brand = QLabel("AeroCull")
        bf = QFont()
        bf.setPointSize(13)
        bf.setBold(True)
        brand.setFont(bf)
        brand.setStyleSheet("color: #F5F5F7; padding-right: 4px;")
        layout.addWidget(brand)

        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText(r"选择或拖放包含索尼 .ARW 的文件夹，例如 F:\拍摄")
        self.folder_edit.editingFinished.connect(lambda: self._try_load_cached_features(silent=True))
        layout.addWidget(self.folder_edit, 1)

        browse_btn = QPushButton("选择目录")
        browse_btn.clicked.connect(self._browse_folder)
        load_cache_btn = QPushButton("载入缓存")
        load_cache_btn.setToolTip("读取该目录已扫描的特征缓存，用于实时拖滑块试算四色分布")
        load_cache_btn.clicked.connect(lambda: self._try_load_cached_features(silent=False))
        open_frv_btn = QPushButton("打开 FastRawViewer")
        open_frv_btn.clicked.connect(self._open_in_frv)
        open_frv_btn.setEnabled(bool(self.frv_prefs.frv_exe))

        self.gpu_badge = QLabel()
        self.gpu_badge.setStyleSheet(
            "background-color: #1D2620; border: 1px solid #2D4636; border-radius: 5px; "
            "padding: 5px 9px; color: #86E0AD; font-size: 12px; font-weight: 600;"
        )
        self._init_gpu_badge()

        self.frv_badge = QLabel()
        self.frv_badge.setStyleSheet(
            "background-color: #202026; border: 1px solid #30303A; border-radius: 5px; "
            "padding: 5px 10px; color: #B4B4C2; font-size: 12px;"
        )

        layout.addWidget(browse_btn)
        layout.addWidget(load_cache_btn)
        layout.addWidget(open_frv_btn)
        layout.addWidget(self.gpu_badge)
        layout.addWidget(self.frv_badge)
        return bar

    def _init_gpu_badge(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
                self.gpu_badge.setText(f"CUDA · {name}")
                self.gpu_badge.setToolTip(f"已启用独显 CUDA 加速：{torch.cuda.get_device_name(0)}")
                return
        except Exception:
            pass
        self.gpu_badge.setText("CPU 模式")
        self.gpu_badge.setStyleSheet(
            "background-color: #26221D; border: 1px solid #4A3C2A; border-radius: 5px; "
            "padding: 5px 9px; color: #E5B976; font-size: 12px;"
        )

    def _build_left_stage(self) -> QWidget:
        stage = QWidget()
        stage.setObjectName("leftStage")
        layout = QVBoxLayout(stage)
        layout.setContentsMargins(16, 12, 14, 12)
        layout.setSpacing(10)

        # 1. Compact Telemetry Strip (Proportional Bar + Clickable Tier Filter Pills)
        strip = QFrame()
        strip.setObjectName("telemetryStrip")
        st_layout = QVBoxLayout(strip)
        st_layout.setContentsMargins(12, 10, 12, 10)
        st_layout.setSpacing(8)

        top_meta = QHBoxLayout()
        self.stage_summary_lbl = QLabel("拖入目录并扫描，或载入缓存实时调节右侧参数")
        self.stage_summary_lbl.setStyleSheet("color: #C8C8D2; font-weight: 600;")

        self.view_btn_group = QButtonGroup(self)
        self.view_btn_group.setExclusive(True)
        self.btn_view_photos = QPushButton("照片明细与预览")
        self.btn_view_photos.setCheckable(True)
        self.btn_view_photos.setChecked(True)
        self.btn_view_photos.setProperty("class", "segBtn")
        self.btn_view_console = QPushButton("扫描日志")
        self.btn_view_console.setCheckable(True)
        self.btn_view_console.setProperty("class", "segBtn")
        self.view_btn_group.addButton(self.btn_view_photos, 0)
        self.view_btn_group.addButton(self.btn_view_console, 1)
        self.view_btn_group.idClicked.connect(lambda idx: self.left_stack.setCurrentIndex(idx))

        top_meta.addWidget(self.stage_summary_lbl, 1)
        top_meta.addWidget(self.btn_view_photos)
        top_meta.addWidget(self.btn_view_console)
        st_layout.addLayout(top_meta)

        self.prop_bar = ProportionBar()
        st_layout.addWidget(self.prop_bar)

        pills_row = QHBoxLayout()
        pills_row.setSpacing(6)
        self.tier_btn_group = QButtonGroup(self)
        self.tier_btn_group.setExclusive(True)

        self.pill_all = self._make_tier_pill("全部 0", "all", checked=True)
        self.pill_best = self._make_tier_pill("3★ 精选 0", "best", dot_hex=TIER_HEX["green"])
        self.pill_backup = self._make_tier_pill("2★ 保底 0", "backup", dot_hex=TIER_HEX["yellow"])
        self.pill_focus_ok = self._make_tier_pill("1★ 备选 0", "focus_ok", dot_hex=TIER_HEX["purple"])
        self.pill_vapor = self._make_tier_pill("水汽 0", "vapor", dot_hex=TIER_HEX["blue"])
        self.pill_rej = self._make_tier_pill("0★ 未选 0", "reject", dot_hex=TIER_HEX["red"])

        for b in (
            self.pill_all,
            self.pill_best,
            self.pill_backup,
            self.pill_focus_ok,
            self.pill_vapor,
            self.pill_rej,
        ):
            pills_row.addWidget(b)
        pills_row.addStretch(1)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("按文件名筛选...")
        self.search_edit.setMinimumWidth(120)
        self.search_edit.setMaximumWidth(185)
        self.search_edit.textChanged.connect(lambda _t: self._search_timer.start())
        pills_row.addWidget(self.search_edit)
        st_layout.addLayout(pills_row)
        layout.addWidget(strip)

        # 2. Main Stack: Page 0 = Table + Darkroom Preview | Page 1 = Console Log
        self.left_stack = QStackedWidget()

        # Page 0: Photo Table + Large Optical Preview (Vertical/Horizontal split)
        photo_split = QSplitter(Qt.Orientation.Vertical)
        photo_split.setHandleWidth(4)

        # Preview area on TOP so photography leads (darkroom feel!)
        preview_box = QFrame()
        preview_box.setObjectName("previewFrame")
        pv_outer = QHBoxLayout(preview_box)
        pv_outer.setContentsMargins(10, 10, 10, 10)
        pv_outer.setSpacing(14)

        self.preview_img_lbl = QLabel("在下方列表选择照片以查看原片预览\n双击列表行可直接用 FastRawViewer 定位原片")
        self.preview_img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_img_lbl.setMinimumSize(360, 230)
        self.preview_img_lbl.setStyleSheet("color: #6C6C78; border: none;")
        pv_outer.addWidget(self.preview_img_lbl, 3)

        info_col = QVBoxLayout()
        info_col.setSpacing(8)
        self.preview_title_lbl = QLabel("未选中照片")
        self.preview_title_lbl.setStyleSheet("color: #F2F2F5; font-size: 14px; font-weight: 700;")
        self.preview_verdict_lbl = QLabel("")
        self.preview_verdict_lbl.setWordWrap(True)
        self.preview_verdict_lbl.setStyleSheet("color: #E5A93B; font-size: 12px; font-weight: 600;")
        self.preview_telemetry_lbl = QLabel("")
        self.preview_telemetry_lbl.setWordWrap(True)
        self.preview_telemetry_lbl.setStyleSheet(
            "color: #A2A2AE; font-family: 'Cascadia Mono', 'Consolas', monospace; "
            "font-size: 12px; line-height: 1.5;"
        )
        self.open_single_frv_btn = QPushButton("在 FastRawViewer 中查看此片")
        self.open_single_frv_btn.setEnabled(False)
        self.open_single_frv_btn.clicked.connect(self._open_selected_in_frv)

        info_col.addWidget(self.preview_title_lbl)
        info_col.addWidget(self.preview_verdict_lbl)
        info_col.addWidget(self.preview_telemetry_lbl)
        info_col.addStretch(1)
        info_col.addWidget(self.open_single_frv_btn)
        pv_outer.addLayout(info_col, 2)
        photo_split.addWidget(preview_box)

        # Virtual high-performance table below (zero freeze even with 10,000+ RAWs)
        self.table_model = PhotoTableModel()
        self.results_table = QTableView()
        self.results_table.setModel(self.table_model)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.results_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.setSortingEnabled(True)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.verticalHeader().setDefaultSectionSize(28)
        hdr = self.results_table.horizontalHeader()
        col_widths = [124, 92, 68, 78, 60, 60]
        for col, w_px in enumerate(col_widths):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.results_table.setColumnWidth(col, w_px)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.results_table.selectionModel().selectionChanged.connect(
            lambda _sel, _desel: self._on_table_selection_changed()
        )
        self.results_table.doubleClicked.connect(lambda _idx: self._open_selected_in_frv())
        photo_split.addWidget(self.results_table)
        photo_split.setSizes([270, 340])
        self.left_stack.addWidget(photo_split)

        # Page 1: Run Console
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.left_stack.addWidget(self.log_box)

        layout.addWidget(self.left_stack, 1)
        return stage

    def _make_tier_pill(
        self, text: str, tier_key: str, checked: bool = False, dot_hex: Optional[str] = None
    ) -> QPushButton:
        btn = QPushButton(text)
        btn.setCheckable(True)
        btn.setChecked(checked)
        btn.setProperty("class", "tierPill")
        if dot_hex:
            btn.setIcon(_dot_icon(dot_hex, 8))
        btn.clicked.connect(lambda: self._set_tier_filter(tier_key))
        self.tier_btn_group.addButton(btn)
        return btn

    def _build_right_inspector(self) -> QFrame:
        pane = QFrame()
        pane.setObjectName("inspectorPane")
        pane.setMinimumWidth(365)
        pane.setMaximumWidth(460)
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        # Profile selector row
        prof_row = QHBoxLayout()
        prof_row.setSpacing(6)
        self.profile_combo = QComboBox()
        self.profile_combo.setToolTip("切换内置预设或已保存的个人参数方案")
        self.profile_combo.activated.connect(self._on_profile_selected)
        save_btn = QPushButton("存方案")
        save_btn.setFixedWidth(64)
        save_btn.clicked.connect(self._save_current_profile)
        del_btn = QPushButton("删")
        del_btn.setFixedWidth(36)
        del_btn.setToolTip("删除当前选中的自定义方案")
        del_btn.clicked.connect(self._delete_current_profile)
        prof_row.addWidget(self.profile_combo, 1)
        prof_row.addWidget(save_btn)
        prof_row.addWidget(del_btn)
        layout.addLayout(prof_row)

        # Segmented inspector sections (no decorative numbers)
        seg_row = QHBoxLayout()
        seg_row.setSpacing(2)
        self.insp_btn_group = QButtonGroup(self)
        self.insp_btn_group.setExclusive(True)
        self.insp_stack = QStackedWidget()

        sections = [
            ("对焦", self._build_insp_focus()),
            ("构图", self._build_insp_framing()),
            ("连拍", self._build_insp_burst()),
            ("模型", self._build_insp_model()),
            ("XMP", self._build_insp_xmp()),
        ]
        for idx, (label, widget) in enumerate(sections):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setChecked(idx == 0)
            btn.setProperty("class", "segBtn")
            self.insp_btn_group.addButton(btn, idx)
            seg_row.addWidget(btn)
            self.insp_stack.addWidget(widget)
        self.insp_btn_group.idClicked.connect(lambda idx: self.insp_stack.setCurrentIndex(idx))
        layout.addLayout(seg_row)
        layout.addWidget(_hairline())

        layout.addWidget(self.insp_stack, 1)

        # Quick switches always accessible at bottom of inspector
        layout.addWidget(_hairline())
        self.recursive_cb = QCheckBox("递归扫描所有子文件夹")
        self.recursive_cb.setChecked(True)

        xmp_mode_row = QHBoxLayout()
        xmp_mode_row.setSpacing(6)
        xmp_mode_lbl = QLabel("已有 .xmp:")
        xmp_mode_lbl.setStyleSheet("color: #C8C8D2;")
        self.xmp_mode_combo = QComboBox()
        self.xmp_mode_combo.addItem("跳过保护（默认不覆写任何已有 .xmp）", "skip")
        self.xmp_mode_combo.addItem("保护手动仅升星（刷新 AeroCull 旧标 · 手标不降星）", "upgrade_only")
        self.xmp_mode_combo.addItem("强制覆写星级与颜色（保留修图参数）", "overwrite")
        self.xmp_mode_combo.setToolTip(
            "跳过保护：绝不改动任何已有 .xmp\n"
            "保护手动仅升星：FRV/LR 手动改过的 .xmp 只允许打更高星绝不降星；\n"
            "  AeroCull 自己自动生成的旧 .xmp 则允许随新预设刷新，保持 FRV 与表格数量一致\n"
            "强制覆写：无条件更新星级与颜色（仍保留 crs/libraw 修图参数）"
        )
        self.xmp_mode_combo.currentIndexChanged.connect(self._on_xmp_mode_changed)
        xmp_mode_row.addWidget(xmp_mode_lbl)
        xmp_mode_row.addWidget(self.xmp_mode_combo, 1)

        self.dryrun_cb = QCheckBox("仅试跑统计（不写入磁盘 .xmp）")
        layout.addWidget(self.recursive_cb)
        layout.addLayout(xmp_mode_row)
        layout.addWidget(self.dryrun_cb)

        return pane

    def _wrap_scroll(self, inner: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        return scroll

    def _build_insp_focus(self) -> QScrollArea:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(2, 4, 8, 12)
        lay.setSpacing(6)

        lay.addWidget(_section_heading("机身对焦峰值门槛"))
        self.ctrl_reject_sharp = ParamRow(
            "失焦淘汰阈值",
            "低于此锐度标红诊断（若整组焦都软且开启保底，会留组内最清晰 1 张标 2★）",
            2.0, 80.0, 0.5, decimals=1,
        )
        self.ctrl_borderline_sharp = ParamRow(
            "合焦锐利阈值",
            "达到此锐度标绿并可进 3★ 精选，介于淘汰与锐利之间标黄（临界对焦）",
            5.0, 100.0, 0.5, decimals=1,
        )
        self.ctrl_burst_rel_floor = ParamRow(
            "连拍相对淘汰比例",
            "同组连拍中低于最锐帧该百分比的照片直接标红剔除",
            30, 95, 1, suffix=" %", is_int=True,
        )
        lay.addWidget(self.ctrl_reject_sharp)
        lay.addWidget(self.ctrl_borderline_sharp)
        lay.addWidget(self.ctrl_burst_rel_floor)

        lay.addWidget(_hairline())
        lay.addWidget(_section_heading("前景 / 背景跑焦检测"))
        self.ctrl_bg_misfocus_ratio = ParamRow(
            "机身与背景锐度比",
            "飞机峰值除以背景峰值低于此值时，判定焦点跑偏到铁丝网或背景",
            0.10, 0.80, 0.02, decimals=2,
        )
        self.ctrl_bg_min_energy = ParamRow(
            "背景纹理触发门槛",
            "仅当背景高频能量高于此值时启用跑焦检测，避免蓝天白云误判",
            15.0, 120.0, 1.0, decimals=1,
        )
        lay.addWidget(self.ctrl_bg_misfocus_ratio)
        lay.addWidget(self.ctrl_bg_min_energy)
        lay.addStretch(1)

        for ctrl in (
            self.ctrl_reject_sharp,
            self.ctrl_borderline_sharp,
            self.ctrl_burst_rel_floor,
            self.ctrl_bg_misfocus_ratio,
            self.ctrl_bg_min_energy,
        ):
            ctrl.valueChanged.connect(lambda _v: self._schedule_live_preview())
        return self._wrap_scroll(w)

    def _build_insp_framing(self) -> QScrollArea:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(2, 4, 8, 12)
        lay.setSpacing(6)

        lay.addWidget(_section_heading("拍法模式"))
        self.closeup_cb = QCheckBox("特写 / 大头照模式（允许机身触边，不标构图提示）")
        self.closeup_cb.stateChanged.connect(self._schedule_live_preview)
        lay.addWidget(self.closeup_cb)

        lay.addWidget(_hairline())
        lay.addWidget(_section_heading("主体占比与切边判定"))
        self.ctrl_min_span = ParamRow(
            "最小飞机跨度",
            "飞机宽或高占画面的最小比例，低于此值标紫提示飞机过小",
            3, 45, 1, suffix=" %", is_int=True,
        )
        self.ctrl_min_area = ParamRow(
            "最小机身掩码面积",
            "分割掩码占画面总面积的最小百分比，避免细长机型被误判过小",
            0.05, 5.00, 0.05, decimals=2, suffix=" %",
        )
        self.ctrl_border_contact = ParamRow(
            "切边最小接触长度",
            "机身触及画幅边缘的连续占比，过小视为轻微擦边不判爆框",
            0.5, 10.0, 0.2, decimals=1, suffix=" %",
        )
        self.ctrl_border_margin = ParamRow(
            "切边检测边界宽度（扫描生效）",
            "距画幅四边该百分比内视为触边，修改后下次扫描生效",
            0.2, 3.0, 0.1, decimals=1, suffix=" %",
        )
        lay.addWidget(self.ctrl_min_span)
        lay.addWidget(self.ctrl_min_area)
        lay.addWidget(self.ctrl_border_contact)
        lay.addWidget(self.ctrl_border_margin)
        lay.addStretch(1)

        for ctrl in (self.ctrl_min_span, self.ctrl_min_area, self.ctrl_border_contact):
            ctrl.valueChanged.connect(lambda _v: self._schedule_live_preview())
        return self._wrap_scroll(w)

    def _build_insp_burst(self) -> QScrollArea:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(2, 4, 8, 12)
        lay.setSpacing(6)

        lay.addWidget(_section_heading("动作保底策略"))
        self.guarantee_cb = QCheckBox("每个动作尽可能至少保留 1 张（整组焦软时保底标 2★）")
        self.guarantee_cb.setChecked(True)
        self.guarantee_cb.stateChanged.connect(self._schedule_live_preview)
        lay.addWidget(self.guarantee_cb)

        self.ctrl_guarantee_min = ParamRow(
            "保底最低清晰度底线",
            "低于此极低值说明整组完全空白/彻底糊死，不强行保底保留",
            0.5, 15.0, 0.5, decimals=1,
        )
        lay.addWidget(self.ctrl_guarantee_min)

        lay.addWidget(_hairline())
        lay.addWidget(_section_heading("连拍序列聚类与选优"))
        self.ctrl_burst_gap = ParamRow(
            "连拍最大间隔时间",
            "相邻照片 EXIF 拍摄时间小于等于此值则归入同一组连拍动作",
            0.2, 10.0, 0.1, decimals=1, suffix=" s",
        )
        self.ctrl_keep_top_k = ParamRow(
            "每组保留 3★ 精选张数",
            "每组连拍取综合得分最高的前 K 张标 3★，其余对焦清晰帧标 1★ 备选",
            1, 5, 1, suffix=" 张", is_int=True,
        )
        self.ctrl_pose_diff = ParamRow(
            "长连拍姿态变化加留阈值",
            "长连拍中另一张高锐帧(>=92%峰值)若飞机位移/尺度变化超过此值，额外保留 3★",
            5, 40, 1, suffix=" %", is_int=True,
        )
        lay.addWidget(self.ctrl_burst_gap)
        lay.addWidget(self.ctrl_keep_top_k)
        lay.addWidget(self.ctrl_pose_diff)
        lay.addStretch(1)

        for ctrl in (
            self.ctrl_guarantee_min,
            self.ctrl_burst_gap,
            self.ctrl_keep_top_k,
            self.ctrl_pose_diff,
        ):
            ctrl.valueChanged.connect(lambda _v: self._schedule_live_preview())
        return self._wrap_scroll(w)

    def _build_insp_model(self) -> QScrollArea:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(2, 4, 8, 12)
        lay.setSpacing(8)

        lay.addWidget(_section_heading("个人偏好打分模型（实时生效）"))
        self.personal_model_cb = QCheckBox("启用个人打分模型（融合你已标 .xmp 的审美偏好）")
        self.personal_model_cb.setChecked(True)
        self.personal_model_cb.stateChanged.connect(self._schedule_live_preview)
        lay.addWidget(self.personal_model_cb)

        self.personal_model_status_lbl = QLabel("")
        self.personal_model_status_lbl.setWordWrap(True)
        self.personal_model_status_lbl.setStyleSheet("color: #9A9AA6; font-size: 11px;")
        lay.addWidget(self.personal_model_status_lbl)
        self._refresh_personal_model_status()

        self.ctrl_personal_weight = ParamRow(
            "个人模型融合权重",
            "0% 仅按光学锐度排序，45% 兼顾光学与个人习惯（拖动实时试算）",
            0, 80, 5, suffix=" %", is_int=True,
        )
        self.ctrl_personal_weight.valueChanged.connect(lambda _v: self._schedule_live_preview())
        lay.addWidget(self.ctrl_personal_weight)

        train_btn = QPushButton("从当前目录已标 .xmp 训练 / 更新个人模型")
        train_btn.clicked.connect(self._train_personal_model)
        lay.addWidget(train_btn)

        lay.addWidget(_hairline())
        lay.addWidget(_section_heading("机翼水汽涡 / 拉水汽检测与对焦补偿"))
        self.vapor_enable_cb = QCheckBox("启用机翼水汽涡识别（GPU CLIP 语义检测）")
        self.vapor_enable_cb.setChecked(True)
        self.vapor_enable_cb.stateChanged.connect(self._schedule_live_preview)
        lay.addWidget(self.vapor_enable_cb)

        self.vapor_comp_cb = QCheckBox("水汽对焦补偿（剔除翼面水雾干扰，盯着机头/座舱/垂尾算锐度）")
        self.vapor_comp_cb.setChecked(True)
        self.vapor_comp_cb.stateChanged.connect(self._schedule_live_preview)
        lay.addWidget(self.vapor_comp_cb)

        self.vapor_blue_cb = QCheckBox("在 FastRawViewer 中给水汽片标蓝（一键滤出拉水汽大片）")
        self.vapor_blue_cb.setChecked(True)
        self.vapor_blue_cb.stateChanged.connect(self._schedule_live_preview)
        lay.addWidget(self.vapor_blue_cb)

        self.ctrl_vapor_thresh = ParamRow(
            "水汽涡判定阈值",
            "越低越灵敏（挑出更多轻度水汽），越高越严格（只挑浓厚机翼水汽涡），拖动即时预览",
            25.0, 85.0, 1.0, decimals=0,
        )
        self.ctrl_vapor_boost = ParamRow(
            "水汽片连拍优先加分",
            "同组连拍中带水汽涡的帧获得额外排序加分，避免水汽大片输给平飞普通帧",
            0, 60, 5, suffix=" %", is_int=True,
        )
        self.ctrl_vapor_thresh.valueChanged.connect(lambda _v: self._schedule_live_preview())
        self.ctrl_vapor_boost.valueChanged.connect(lambda _v: self._schedule_live_preview())
        lay.addWidget(self.ctrl_vapor_thresh)
        lay.addWidget(self.ctrl_vapor_boost)

        lay.addWidget(_hairline())
        lay.addWidget(_section_heading("解码与 AI 检测模型（下次扫描生效）"))

        lay.addWidget(QLabel("解码模式"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("智能两阶段（满血预览直用 / 低清自动 LibRaw）", "smart")
        self.mode_combo.addItem("极致速度（全程仅内嵌预览）", "preview")
        self.mode_combo.addItem("全量 LibRaw 半尺寸解码", "libraw")
        lay.addWidget(self.mode_combo)

        lay.addWidget(QLabel("YOLO 实例分割权重"))
        self.model_combo = QComboBox()
        self.model_combo.addItem("yolo11s-seg.pt（推荐均衡）", "yolo11s-seg.pt")
        self.model_combo.addItem("yolo11n-seg.pt（极速轻量）", "yolo11n-seg.pt")
        self.model_combo.addItem("yolo11m-seg.pt（最高精度）", "yolo11m-seg.pt")
        lay.addWidget(self.model_combo)

        lay.addWidget(QLabel("GPU 推理分辨率"))
        self.imgsz_combo = QComboBox()
        for sz, desc in [
            (640, "640（最快）"),
            (800, "800（推荐均衡）"),
            (960, "960（远景小机增强）"),
            (1280, "1280（极限远景）"),
        ]:
            self.imgsz_combo.addItem(desc, sz)
        lay.addWidget(self.imgsz_combo)

        self.ctrl_conf = ParamRow(
            "飞机检测置信度",
            "调低可减少机腹/大仰角/特写漏检，调高减少误检",
            0.05, 0.70, 0.01, decimals=2,
        )
        self.ctrl_preview_min_edge = ParamRow(
            "触发 LibRaw 精算预览阈值",
            "智能模式下，ARW 内嵌预览长边低于此像素数才触发 LibRaw 精算",
            1200, 5000, 100, suffix=" px", is_int=True,
        )
        lay.addWidget(self.ctrl_conf)
        lay.addWidget(self.ctrl_preview_min_edge)

        lay.addWidget(_hairline())
        lay.addWidget(_section_heading("硬件并发调优"))
        self.ctrl_batch_size = ParamRow(
            "GPU 批大小 (batch)",
            "RTX 3050 Ti (4GB 显存) 推荐 6–8",
            1, 16, 1, is_int=True,
        )
        self.ctrl_io_workers = ParamRow(
            "读盘并发线程",
            "NVMe SSD 建议 6–8；外置机械盘建议 2–4",
            1, 12, 1, is_int=True,
        )
        self.ctrl_libraw_workers = ParamRow(
            "对焦 / LibRaw 并发线程",
            "本机 8 核 16 线程推荐 6–8",
            1, 16, 1, is_int=True,
        )
        lay.addWidget(self.ctrl_batch_size)
        lay.addWidget(self.ctrl_io_workers)
        lay.addWidget(self.ctrl_libraw_workers)
        lay.addStretch(1)
        return self._wrap_scroll(w)

    def _build_insp_xmp(self) -> QScrollArea:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(2, 4, 8, 12)
        lay.setSpacing(8)

        lay.addWidget(_section_heading("FastRawViewer XMP 标签协议"))
        self.label_style_combo = QComboBox()
        self.label_style_combo.addItem("自动对齐本机 FastRawViewer 设置", "auto")
        self.label_style_combo.addItem("Lightroom 颜色 (Red / Yellow / Green / Purple)", "lightroom_color")
        self.label_style_combo.addItem("Adobe Bridge (Select / Second / Approved / To Do)", "adobe_bridge")
        self.label_style_combo.addItem("Lightroom 审核状态", "lightroom_review")
        self.label_style_combo.currentIndexChanged.connect(self._on_mapping_changed)
        lay.addWidget(self.label_style_combo)

        naming_str = "文件名.ARW.xmp" if self.frv_prefs.xmp_naming_scheme == 1 else "文件名.xmp"
        info = QLabel(
            f"检测状态：{'已同步本机 FRV 注册表' if self.frv_prefs.detected else '使用默认 XMP 规范'}  |  命名：{naming_str}"
        )
        info.setStyleSheet("color: #7D7D8A; font-size: 11px;")
        info.setWordWrap(True)
        lay.addWidget(info)

        lay.addWidget(_hairline())
        lay.addWidget(_section_heading("维度一：星级 = 动作选片层级（对齐你的 1/2/3★ 习惯）"))
        g_star = QGridLayout()
        g_star.setHorizontalSpacing(8)
        g_star.setVerticalSpacing(6)
        self.rating_best_spin = self._make_star_row(g_star, 0, "动作最佳精选（每组第 1）")
        self.rating_backup_spin = self._make_star_row(g_star, 1, "焦稍软但动作可留 / 保底")
        self.rating_focus_ok_spin = self._make_star_row(g_star, 2, "对焦不错但非同组最佳")
        self.rating_rej_spin = self._make_star_row(g_star, 3, "未入选 / 淘汰")
        lay.addLayout(g_star)

        lay.addWidget(_hairline())
        lay.addWidget(_section_heading("维度二：颜色 = 客观画面诊断（与星级独立不重复）"))
        g_col = QGridLayout()
        g_col.setHorizontalSpacing(8)
        g_col.setVerticalSpacing(6)
        self.color_sharp_combo = self._make_color_row(g_col, 0, "合焦极锐且构图完整")
        self.color_soft_combo = self._make_color_row(g_col, 1, "对焦临界 / 略软")
        self.color_framing_combo = self._make_color_row(g_col, 2, "构图切边 / 飞机偏小")
        self.color_blur_combo = self._make_color_row(g_col, 3, "明显失焦 / 跑焦 / 无机")
        self.color_vapor_combo = self._make_color_row(g_col, 4, "机翼水汽涡 / 拉水汽")
        lay.addLayout(g_col)

        lay.addWidget(_hairline())
        lay.addWidget(_section_heading("资源管理器右键菜单"))
        ctx_row = QHBoxLayout()
        reg_btn = QPushButton("安装右键菜单")
        reg_btn.clicked.connect(self._register_ctx)
        unreg_btn = QPushButton("卸载右键菜单")
        unreg_btn.clicked.connect(self._unregister_ctx)
        ctx_row.addWidget(reg_btn)
        ctx_row.addWidget(unreg_btn)
        lay.addLayout(ctx_row)

        reset_btn = QPushButton("恢复全部均衡默认参数")
        reset_btn.clicked.connect(
            lambda: self._apply_config_to_widgets(CullConfig.from_preset("balanced"))
        )
        lay.addWidget(reset_btn)
        lay.addStretch(1)
        return self._wrap_scroll(w)

    def _make_star_row(self, grid: QGridLayout, row: int, label: str) -> QSpinBox:
        grid.addWidget(QLabel(label), row, 0)
        r_spin = QSpinBox()
        r_spin.setRange(0, 5)
        r_spin.setSuffix(" ★")
        r_spin.setFixedWidth(72)
        r_spin.valueChanged.connect(self._on_mapping_changed)
        grid.addWidget(r_spin, row, 1)
        return r_spin

    def _make_color_row(self, grid: QGridLayout, row: int, label: str) -> QComboBox:
        grid.addWidget(QLabel(label), row, 0)
        c_combo = QComboBox()
        for disp, key in COLOR_CHOICES:
            c_combo.addItem(disp, key)
        c_combo.currentIndexChanged.connect(self._on_mapping_changed)
        grid.addWidget(c_combo, row, 1)
        return c_combo

    def _refresh_personal_model_status(self) -> None:
        m = self._personal_model
        if m and m.is_valid:
            src = Path(m.source_folder).name if m.source_folder else "本地"
            self.personal_model_status_lbl.setText(
                f"已加载个人模型（来源 {src} · {m.n_positive} 正样本 / {m.n_negative} 负样本 · 5折 AUC {m.cv_auc:.3f}）"
            )
            self.personal_model_status_lbl.setStyleSheet("color: #86E0AD; font-size: 11px;")
        else:
            self.personal_model_status_lbl.setText(
                "尚未训练个人模型：选定你在 FRV 手标过星级的目录点击下方按钮即可一键学习。"
            )
            self.personal_model_status_lbl.setStyleSheet("color: #8E8E9B; font-size: 11px;")

    def _train_personal_model(self) -> None:
        folder = self._validate_folder()
        if not folder:
            return
        try:
            model = train_personal_model_from_folder(
                folder=folder,
                recursive=self.recursive_cb.isChecked(),
                frv_prefs=self.frv_prefs,
                burst_gap_sec=round(self.ctrl_burst_gap.value(), 2),
            )
            self._personal_model = model
            self._refresh_personal_model_status()
            self._append_log(
                f"个人模型训练成功！来源 {folder} | 样本 {model.n_total} "
                f"(正 {model.n_positive} / 负 {model.n_negative}) | 5折 AUC = {model.cv_auc:.3f}"
            )
            self._schedule_live_preview()
            QMessageBox.information(
                self,
                "个人模型训练完成",
                f"已根据 {folder.name} 中的手动 .xmp 评分完成训练并自动生效！\n"
                f"正样本：{model.n_positive} 张 | 负样本：{model.n_negative} 张 | 5 折交叉验证 AUC：{model.cv_auc:.3f}",
            )
        except Exception as exc:
            QMessageBox.warning(self, "无法训练个人模型", str(exc))

    def _build_bottom_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("bottomBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(12)

        left_prog = QVBoxLayout()
        left_prog.setSpacing(4)
        self.status_lbl = QLabel("就绪 — 拖入索尼 .ARW 文件夹即可开始初筛")
        self.status_lbl.setStyleSheet("color: #A2A2AE; font-size: 12px;")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        left_prog.addWidget(self.status_lbl)
        left_prog.addWidget(self.progress_bar)
        layout.addLayout(left_prog, 1)

        self.cancel_btn = QPushButton("停止")
        self.cancel_btn.setObjectName("dangerBtn")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_run)

        self.rescore_btn = QPushButton("从缓存秒级重写 .xmp")
        self.rescore_btn.setObjectName("secondaryActionBtn")
        self.rescore_btn.clicked.connect(self._start_rescore)

        self.scan_btn = QPushButton("开始扫描并写入 .xmp")
        self.scan_btn.setObjectName("primaryBtn")
        self.scan_btn.clicked.connect(self._start_scan)

        layout.addWidget(self.cancel_btn)
        layout.addWidget(self.rescore_btn)
        layout.addWidget(self.scan_btn)
        return bar

    # ------------------------------------------------------------------
    # Config Synchronization & Named Profiles
    # ------------------------------------------------------------------
    def _apply_config_to_widgets(self, cfg: CullConfig) -> None:
        self._loading_config = True
        try:
            self._set_combo_data(self.mode_combo, cfg.decode_mode)
            self.recursive_cb.setChecked(cfg.recursive)
            self.closeup_cb.setChecked(cfg.allow_closeup)
            self._set_combo_data(self.xmp_mode_combo, cfg.xmp_write_mode)
            self.dryrun_cb.setChecked(cfg.dry_run)

            self.ctrl_reject_sharp.setValue(cfg.sharp_reject_threshold)
            self.ctrl_borderline_sharp.setValue(cfg.sharp_borderline_threshold)
            self.ctrl_burst_rel_floor.setValue(round(cfg.burst_rel_sharp_floor * 100))
            self.ctrl_bg_misfocus_ratio.setValue(cfg.bg_misfocus_ratio)
            self.ctrl_bg_min_energy.setValue(cfg.bg_min_energy_for_misfocus)

            self.ctrl_min_span.setValue(round(cfg.min_span_ratio * 100))
            self.ctrl_min_area.setValue(cfg.min_area_ratio * 100.0)
            self.ctrl_border_margin.setValue(cfg.border_margin * 100.0)
            self.ctrl_border_contact.setValue(cfg.border_contact_min_ratio * 100.0)

            self.guarantee_cb.setChecked(cfg.guarantee_one_per_burst)
            self.ctrl_guarantee_min.setValue(cfg.guarantee_min_focus)
            self.ctrl_burst_gap.setValue(cfg.burst_gap_sec)
            self.ctrl_keep_top_k.setValue(cfg.burst_keep_top_k)
            self.ctrl_pose_diff.setValue(round(cfg.burst_pose_diff_keep * 100))

            self.personal_model_cb.setChecked(cfg.use_personal_model)
            self.ctrl_personal_weight.setValue(round(cfg.personal_model_weight * 100))
            self.vapor_enable_cb.setChecked(cfg.enable_vapor_detection)
            self.vapor_comp_cb.setChecked(cfg.vapor_focus_compensation)
            self.vapor_blue_cb.setChecked(cfg.vapor_tag_blue)
            self.ctrl_vapor_thresh.setValue(cfg.vapor_threshold)
            self.ctrl_vapor_boost.setValue(round(cfg.vapor_quality_boost * 100))
            self._set_combo_data(self.model_combo, cfg.model_name)
            self._set_combo_data(self.imgsz_combo, cfg.imgsz)
            self.ctrl_conf.setValue(cfg.conf_threshold)
            self.ctrl_preview_min_edge.setValue(cfg.preview_min_long_edge)
            self.ctrl_batch_size.setValue(cfg.batch_size)
            self.ctrl_io_workers.setValue(cfg.io_workers)
            self.ctrl_libraw_workers.setValue(cfg.libraw_workers)

            self._set_combo_data(self.label_style_combo, cfg.label_style_mode)
            self.rating_best_spin.setValue(cfg.rating_best)
            self.rating_backup_spin.setValue(cfg.rating_backup)
            self.rating_focus_ok_spin.setValue(cfg.rating_focus_ok)
            self.rating_rej_spin.setValue(cfg.rating_reject)

            self._set_combo_data(self.color_sharp_combo, cfg.color_sharp)
            self._set_combo_data(self.color_soft_combo, cfg.color_soft)
            self._set_combo_data(self.color_framing_combo, cfg.color_framing)
            self._set_combo_data(self.color_blur_combo, cfg.color_blur)
            self._set_combo_data(self.color_vapor_combo, cfg.color_vapor)
        finally:
            self._loading_config = False

        self._refresh_frv_banner()
        self._schedule_live_preview()

    def build_config(self) -> CullConfig:
        prof_data = self.profile_combo.currentData() if hasattr(self, "profile_combo") else None
        preset_name = prof_data[1] if (prof_data and prof_data[0] == "builtin") else "balanced"
        return CullConfig(
            preset=preset_name,
            decode_mode=self.mode_combo.currentData(),
            model_name=self.model_combo.currentData(),
            imgsz=int(self.imgsz_combo.currentData()),
            conf_threshold=round(self.ctrl_conf.value(), 3),
            batch_size=self.ctrl_batch_size.int_value(),
            io_workers=self.ctrl_io_workers.int_value(),
            libraw_workers=self.ctrl_libraw_workers.int_value(),
            recursive=self.recursive_cb.isChecked(),
            allow_closeup=self.closeup_cb.isChecked(),
            border_margin=round(self.ctrl_border_margin.value() / 100.0, 4),
            border_contact_min_ratio=round(self.ctrl_border_contact.value() / 100.0, 4),
            min_span_ratio=round(self.ctrl_min_span.value() / 100.0, 4),
            min_area_ratio=round(self.ctrl_min_area.value() / 100.0, 5),
            sharp_reject_threshold=round(self.ctrl_reject_sharp.value(), 2),
            sharp_borderline_threshold=round(self.ctrl_borderline_sharp.value(), 2),
            bg_misfocus_ratio=round(self.ctrl_bg_misfocus_ratio.value(), 3),
            bg_min_energy_for_misfocus=round(self.ctrl_bg_min_energy.value(), 2),
            preview_min_long_edge=self.ctrl_preview_min_edge.int_value(),
            burst_gap_sec=round(self.ctrl_burst_gap.value(), 2),
            burst_keep_top_k=self.ctrl_keep_top_k.int_value(),
            burst_rel_sharp_floor=round(self.ctrl_burst_rel_floor.value() / 100.0, 3),
            burst_pose_diff_keep=round(self.ctrl_pose_diff.value() / 100.0, 3),
            guarantee_one_per_burst=self.guarantee_cb.isChecked(),
            guarantee_min_focus=round(self.ctrl_guarantee_min.value(), 2),
            use_personal_model=self.personal_model_cb.isChecked(),
            personal_model_weight=round(self.ctrl_personal_weight.value() / 100.0, 3),
            enable_vapor_detection=self.vapor_enable_cb.isChecked(),
            vapor_threshold=round(self.ctrl_vapor_thresh.value(), 1),
            vapor_focus_compensation=self.vapor_comp_cb.isChecked(),
            vapor_quality_boost=round(self.ctrl_vapor_boost.value() / 100.0, 3),
            vapor_tag_blue=self.vapor_blue_cb.isChecked(),
            xmp_write_mode=self.xmp_mode_combo.currentData(),
            label_style_mode=self.label_style_combo.currentData(),
            dry_run=self.dryrun_cb.isChecked(),
            rating_best=int(self.rating_best_spin.value()),
            rating_backup=int(self.rating_backup_spin.value()),
            rating_focus_ok=int(self.rating_focus_ok_spin.value()),
            rating_reject=int(self.rating_rej_spin.value()),
            color_sharp=self.color_sharp_combo.currentData(),
            color_soft=self.color_soft_combo.currentData(),
            color_framing=self.color_framing_combo.currentData(),
            color_blur=self.color_blur_combo.currentData(),
            color_vapor=self.color_vapor_combo.currentData(),
        )

    @staticmethod
    def _set_combo_data(combo: QComboBox, target) -> None:
        idx = combo.findData(target)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _refresh_profile_combo(self) -> None:
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        self.profile_combo.addItem("预设：均衡默认", ("builtin", "balanced"))
        self.profile_combo.addItem("预设：保守留片", ("builtin", "conservative"))
        self.profile_combo.addItem("预设：严格精选", ("builtin", "strict"))
        for name in sorted(self._saved_profiles.keys()):
            self.profile_combo.addItem(f"方案：{name}", ("user", name))
        self.profile_combo.blockSignals(False)

    def _on_profile_selected(self) -> None:
        data = self.profile_combo.currentData()
        if not data:
            return
        kind, name = data
        if kind == "builtin":
            cur = self.build_config()
            new_cfg = CullConfig.from_preset(
                name,
                decode_mode=cur.decode_mode,
                recursive=cur.recursive,
                allow_closeup=cur.allow_closeup,
                xmp_write_mode=cur.xmp_write_mode,
                dry_run=cur.dry_run,
                label_style_mode=cur.label_style_mode,
                model_name=cur.model_name,
                imgsz=cur.imgsz,
                guarantee_one_per_burst=cur.guarantee_one_per_burst,
                guarantee_min_focus=cur.guarantee_min_focus,
                use_personal_model=cur.use_personal_model,
                personal_model_weight=cur.personal_model_weight,
                rating_best=cur.rating_best,
                rating_backup=cur.rating_backup,
                rating_focus_ok=cur.rating_focus_ok,
                rating_reject=cur.rating_reject,
                color_sharp=cur.color_sharp,
                color_soft=cur.color_soft,
                color_framing=cur.color_framing,
                color_blur=cur.color_blur,
            )
            self._apply_config_to_widgets(new_cfg)
            self._append_log(f"已切换内置预设：{name}")
        elif kind == "user" and name in self._saved_profiles:
            self._apply_config_to_widgets(CullConfig.from_dict(self._saved_profiles[name]))
            self._append_log(f"已载入自定义方案：{name}")

    def _save_current_profile(self) -> None:
        name, ok = QInputDialog.getText(
            self, "保存参数方案", "输入方案名称（如：航展喷气机 / 特写大头照 / 夜拍高感）："
        )
        name = name.strip()
        if not ok or not name:
            return
        self._saved_profiles = save_named_profile(name, self.build_config())
        self._refresh_profile_combo()
        idx = self.profile_combo.findData(("user", name))
        if idx >= 0:
            self.profile_combo.setCurrentIndex(idx)
        self._append_log(f"已保存自定义方案：{name}")

    def _delete_current_profile(self) -> None:
        data = self.profile_combo.currentData()
        if not data or data[0] != "user":
            QMessageBox.information(self, "提示", "内置预设不可删除，请先选择一个自定义方案。")
            return
        name = data[1]
        self._saved_profiles = delete_named_profile(name)
        self._refresh_profile_combo()
        self._append_log(f"已删除自定义方案：{name}")

    def _on_mapping_changed(self) -> None:
        if self._loading_config:
            return
        self._refresh_frv_banner()
        self._schedule_live_preview()

    def _refresh_frv_banner(self) -> None:
        mode = self.label_style_combo.currentData() if hasattr(self, "label_style_combo") else "auto"
        lmap = resolve_label_map(mode, self.frv_prefs)
        cfg = self.build_config() if hasattr(self, "rating_best_spin") else CullConfig()
        style_text = FRV_STYLE_DISPLAY_ZH.get(
            self.frv_prefs.label_style_name, self.frv_prefs.label_style_name
        )
        prefix = "FRV 已对齐" if self.frv_prefs.detected else "XMP 默认"
        self.frv_badge.setText(f"{prefix} · {self.frv_prefs.label_style_name.replace('_', ' ')}")
        self.frv_badge.setToolTip(
            f"本机 FastRawViewer 设置：{style_text}\n"
            f"星级(动作选片)：{cfg.rating_best}★精选 / {cfg.rating_backup}★动作保底 / "
            f"{cfg.rating_focus_ok}★对焦备选 / {cfg.rating_reject}★未选\n"
            f"颜色(客观诊断)：锐利={lmap[cfg.color_sharp]} | 临界={lmap[cfg.color_soft]} | "
            f"构图={lmap[cfg.color_framing]} | 失焦={lmap[cfg.color_blur]}"
        )

    # ------------------------------------------------------------------
    # Real-Time Cache Preview, Proportion Bar & Results Table
    # ------------------------------------------------------------------
    def _on_xmp_mode_changed(self) -> None:
        if self._loading_config or not self._current_decisions:
            return
        self._refresh_telemetry_and_table(is_live_preview=True)

    def _schedule_disk_xmp_scan(self) -> None:
        """Scan existing disk .xmp sidecars asynchronously off the UI thread."""
        self._xmp_scan_req_id += 1
        req_id = self._xmp_scan_req_id
        paths = [f.path for f in self._cached_features]
        if not paths:
            self._disk_xmp_states = {}
            return
        frv_prefs = self.frv_prefs

        def _worker() -> None:
            states: Dict[str, ExistingXMPState] = {}
            by_dir: Dict[str, List[str]] = {}
            for p_str in paths:
                parent = str(Path(p_str).parent)
                by_dir.setdefault(parent, []).append(p_str)
            for dir_str, p_list in by_dir.items():
                if req_id != self._xmp_scan_req_id:
                    return
                dir_path = Path(dir_str)
                if not dir_path.exists():
                    continue
                try:
                    existing_xmps = {
                        entry.name.lower()
                        for entry in dir_path.iterdir()
                        if entry.name.lower().endswith(".xmp")
                    }
                except OSError:
                    continue
                if not existing_xmps:
                    continue
                for p_str in p_list:
                    if req_id != self._xmp_scan_req_id:
                        return
                    xmp_path = frv_prefs.xmp_path_for(Path(p_str))
                    if xmp_path.name.lower() in existing_xmps:
                        st = read_xmp_state(xmp_path)
                        if st.exists:
                            states[p_str] = st
            self._signals.xmp_states_ready.emit(req_id, states)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_xmp_states_ready(self, req_id: int, states: Dict[str, ExistingXMPState]) -> None:
        if req_id != self._xmp_scan_req_id:
            return
        self._disk_xmp_states = states
        if self._current_decisions:
            self._refresh_telemetry_and_table(is_live_preview=True)
            if self._selected_photo_path():
                self._on_table_selection_changed()

    def _describe_disk_star_diff(
        self, path_str: str, calc_rating: int, write_mode: str
    ) -> tuple[str, str, str]:
        """Return (star_display, star_flag, tooltip) comparing calculated rating vs disk .xmp."""
        st = self._disk_xmp_states.get(path_str)
        if not st or not st.exists or st.rating is None or st.rating == calc_rating:
            return f"{calc_rating}★", "", ""
        disk_r = st.rating
        disk_lbl = f" {st.label}" if st.label else ""
        if not st.is_aerocull_only:
            if write_mode == "skip" or (write_mode == "upgrade_only" and calc_rating <= disk_r):
                return (
                    f"{calc_rating}★ (手{disk_r}★)",
                    "manual",
                    f"磁盘为 FastRawViewer/外部手动标的 {disk_r}★{disk_lbl}，当前写入策略将保护不降星",
                )
            return (
                f"{calc_rating}★ (手{disk_r}★)",
                "stale",
                f"磁盘当前为 FRV/外部标的 {disk_r}★{disk_lbl}，执行写入后将更新为 {calc_rating}★",
            )
        if write_mode == "skip":
            return (
                f"{calc_rating}★ (盘{disk_r}★)",
                "skip",
                f"磁盘已有上次 AeroCull 写入的 {disk_r}★{disk_lbl}，当前「跳过保护」模式不会改写",
            )
        return (
            f"{calc_rating}★ (旧{disk_r}★)",
            "stale",
            f"磁盘为上次 AeroCull 旧标 {disk_r}★{disk_lbl}，点击「缓存秒级重写 .xmp」将刷新为 {calc_rating}★",
        )

    def load_features_for_preview(
        self,
        features: List[PhotoFeatures],
        disk_xmp_states: Optional[Dict[str, ExistingXMPState]] = None,
    ) -> None:
        """Load features directly into the workbench (used by cache load & tests)."""
        self._cached_features = list(features)
        self._feat_map = {f.path: f for f in self._cached_features}
        if disk_xmp_states is not None:
            self._xmp_scan_req_id += 1
            self._disk_xmp_states = dict(disk_xmp_states)
        else:
            self._disk_xmp_states = {}
            self._schedule_disk_xmp_scan()
        self._run_live_preview_rescore()

    def _try_load_cached_features(self, silent: bool = True, verify_exists: bool = False) -> None:
        txt = self.folder_edit.text().strip()
        if not txt:
            return
        folder = Path(txt)
        if not folder.exists() or not folder.is_dir():
            return
        try:
            with FeatureCache() as cache:
                feats = cache.load_for_folder(folder, recursive=self.recursive_cb.isChecked())
            valid = [f for f in feats if Path(f.path).exists()] if verify_exists else feats
        except Exception as exc:
            if not silent:
                QMessageBox.warning(self, "读取缓存失败", str(exc))
            return

        if valid:
            self.load_features_for_preview(valid)
            if not silent:
                self._append_log(f"已载入 {len(valid)} 条本地特征缓存，拖动右侧滑块可实时预览四色分布。")
        else:
            self._cached_features = []
            self._feat_map = {}
            self._current_decisions = {}
            self._disk_xmp_states = {}
            self._update_telemetry({"best": 0, "backup": 0, "focus_ok": 0, "reject": 0}, 0)
            self.table_model.set_rows([])
            self.stage_summary_lbl.setText("该目录暂无本地缓存 — 点击右下角「开始扫描并写入 .xmp」")
            if not silent:
                QMessageBox.information(
                    self, "暂无缓存", "该目录尚未扫描过，请先点击右下角「开始扫描并写入 .xmp」。"
                )

    def _schedule_live_preview(self) -> None:
        if self._loading_config or not self._cached_features:
            return
        self._live_preview_timer.start()

    def _refresh_telemetry_and_table(self, is_live_preview: bool = True) -> None:
        decs = self._current_decisions
        if not decs:
            return
        counts = {"best": 0, "backup": 0, "focus_ok": 0, "reject": 0, "vapor": 0}
        for d in decs.values():
            counts[d.tier] = counts.get(d.tier, 0) + 1
            if d.has_vapor:
                counts["vapor"] += 1
        self._update_telemetry(counts, len(decs), is_live_preview=is_live_preview)
        self._populate_results_table()

    def _run_live_preview_rescore(self) -> None:
        if not self._cached_features:
            return
        cfg = self.build_config()
        decs = score_photos(self._cached_features, cfg, personal_model=self._personal_model)
        self._current_decisions = decs
        self._refresh_telemetry_and_table(is_live_preview=True)

    def _update_telemetry(
        self, counts: Dict[str, int], total: int, is_live_preview: bool = False
    ) -> None:
        cfg = self.build_config()
        c_best = counts.get("best", 0)
        c_backup = counts.get("backup", 0)
        c_ok = counts.get("focus_ok", 0)
        c_rej = counts.get("reject", 0)
        c_vap = counts.get("vapor", 0)

        self.prop_bar.set_segments(
            [
                (c_best, TIER_HEX["green"]),
                (c_backup, TIER_HEX["yellow"]),
                (c_ok, TIER_HEX["purple"]),
                (c_rej, TIER_HEX["red"]),
            ]
        )

        self.pill_all.setText(f"全部 {total}")
        self.pill_best.setText(f"{cfg.rating_best}★ 精选 {c_best}")
        self.pill_backup.setText(f"{cfg.rating_backup}★ 保底 {c_backup}")
        self.pill_focus_ok.setText(f"{cfg.rating_focus_ok}★ 备选 {c_ok}")
        self.pill_vapor.setText(f"水汽 {c_vap}")
        self.pill_rej.setText(f"{cfg.rating_reject}★ 未选 {c_rej}")

        if total > 0:
            kept = c_best + c_backup + c_ok
            keep_pct = 100.0 * kept / total
            mode_tag = "实时参数试算" if is_live_preview else "初筛结果"
            vap_txt = f" · 水汽涡 {c_vap} 张" if c_vap > 0 else ""

            disk_note = ""
            if self._disk_xmp_states and self._current_decisions:
                wmode = cfg.xmp_write_mode
                n_manual_kept = 0
                n_stale = 0
                n_skip_diff = 0
                for p_str, dec in self._current_decisions.items():
                    st = self._disk_xmp_states.get(p_str)
                    if not st or not st.exists or st.rating is None or st.rating == dec.rating:
                        continue
                    if not st.is_aerocull_only:
                        if wmode == "skip" or (wmode == "upgrade_only" and dec.rating <= st.rating):
                            n_manual_kept += 1
                    elif wmode == "skip":
                        n_skip_diff += 1
                    else:
                        n_stale += 1
                parts = []
                if n_manual_kept > 0:
                    parts.append(f"FRV手标保留 {n_manual_kept}")
                if n_stale > 0:
                    parts.append(f"旧标待刷新 {n_stale}")
                elif n_skip_diff > 0:
                    parts.append(f"磁盘旧标差异 {n_skip_diff}")
                if parts:
                    disk_note = " · " + " / ".join(parts)

            self.stage_summary_lbl.setText(
                f"{mode_tag}：{total} 张  |  精选+保底 {c_best + c_backup} 张 · 总保留 {kept} 张 ({keep_pct:.1f}%){vap_txt}{disk_note}"
            )

    def _set_tier_filter(self, tier_key: str) -> None:
        self._active_tier_filter = tier_key
        self._populate_results_table()

    def _populate_results_table(self) -> None:
        if not self._current_decisions:
            self.table_model.set_rows([])
            return

        query = self.search_edit.text().strip().lower()
        feat_map = self._feat_map
        lmap = resolve_label_map(self.label_style_combo.currentData(), self.frv_prefs)
        write_mode = str(self.xmp_mode_combo.currentData() or "skip")

        rows: List[tuple] = []
        tier_filter = self._active_tier_filter
        for path_str, dec in self._current_decisions.items():
            if tier_filter == "vapor":
                if not dec.has_vapor:
                    continue
            elif tier_filter != "all" and dec.tier != tier_filter:
                continue
            feat = feat_map.get(path_str)
            fname = feat.filename if feat else Path(path_str).name
            if query and query not in fname.lower() and query not in dec.reason.lower():
                continue
            label_text = lmap.get(dec.color_key, dec.color_key)
            span_pct = (feat.span_ratio * 100.0) if (feat and feat.has_airplane) else -1.0
            star_disp, star_flag, star_tip = self._describe_disk_star_diff(
                path_str, dec.rating, write_mode
            )
            rows.append(
                (
                    fname,
                    dec.rating,
                    label_text,
                    dec.color_key,
                    dec.burst_id,
                    dec.burst_rank,
                    dec.burst_size,
                    dec.focus_score,
                    span_pct,
                    dec.reason,
                    dec.path,
                    star_disp,
                    star_flag,
                    star_tip,
                )
            )

        self.table_model.set_rows(rows)

    def _selected_photo_path(self) -> Optional[str]:
        sel = self.results_table.selectionModel()
        if sel is None:
            return None
        indexes = sel.selectedRows()
        if not indexes:
            return None
        return self.table_model.path_at(indexes[0].row())

    def _on_table_selection_changed(self) -> None:
        path_str = self._selected_photo_path()
        if not path_str:
            self.open_single_frv_btn.setEnabled(False)
            return
        self.open_single_frv_btn.setEnabled(bool(self.frv_prefs.frv_exe))

        dec = self._current_decisions.get(path_str)
        feat = self._feat_map.get(path_str)
        self.preview_title_lbl.setText(Path(path_str).name)

        if dec:
            hex_c = TIER_HEX.get(dec.color_key, "#E5A93B")
            self.preview_verdict_lbl.setStyleSheet(
                f"color: {hex_c}; font-size: 12px; font-weight: 700;"
            )
            self.preview_verdict_lbl.setText(f"{dec.rating}★  {dec.reason}")
        else:
            self.preview_verdict_lbl.setText("")

        if feat:
            shutter = (
                f"1/{int(round(1.0 / feat.shutter_sec))}s"
                if feat.shutter_sec and 0 < feat.shutter_sec < 1.0
                else (f"{feat.shutter_sec:.2f}s" if feat.shutter_sec else "-")
            )
            vap_line = f"\n水汽   {feat.vapor_score:.1f} 分" if feat.vapor_analyzed else ""
            disk_st = self._disk_xmp_states.get(path_str)
            if disk_st and disk_st.exists:
                src_tag = "AeroCull 自动" if disk_st.is_aerocull_only else "FRV/外部手动"
                dr = "-" if disk_st.rating is None else f"{disk_st.rating}★"
                dl = f" {disk_st.label}" if disk_st.label else ""
                disk_line = f"\n磁盘   {dr}{dl} ({src_tag})"
            else:
                disk_line = ""
            self.preview_telemetry_lbl.setText(
                f"机身   {feat.camera_model or '-'}\n"
                f"参数   {feat.focal_length_mm or '-'}mm  {shutter}  ISO {feat.iso or '-'}\n"
                f"预览   {feat.preview_width} x {feat.preview_height}\n"
                f"锐度   {feat.active_focus_score:.1f}  (去雾峰 {feat.active_exposed_focus:.1f} / 锐变 {feat.active_acutance_ratio:.2f})\n"
                f"占比   跨度 {feat.span_ratio*100:.1f}%  面积 {feat.area_ratio*100:.2f}%{vap_line}{disk_line}"
            )
        else:
            self.preview_telemetry_lbl.setText("")

        self.preview_img_lbl.setText("正在读取 .ARW 内嵌预览...")
        self._pending_thumb_path = path_str
        self._thumb_timer.start()

    def _dispatch_thumb_load(self) -> None:
        path_str = self._pending_thumb_path
        if not path_str or path_str != self._selected_photo_path():
            return
        self._thumb_req_id += 1
        req_id = self._thumb_req_id

        def _load_thumb(target_path: str, my_id: int) -> None:
            try:
                if my_id != self._thumb_req_id:
                    return
                img, _ = read_arw_preview_and_exif(Path(target_path))
                if my_id != self._thumb_req_id:
                    return
                if img is None:
                    self._signals.thumb_ready.emit(target_path, None)
                    return
                h, w = img.shape[:2]
                scale = min(760.0 / max(w, 1), 460.0 / max(h, 1), 1.0)
                if scale < 1.0:
                    img = cv2.resize(
                        img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR
                    )
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                self._signals.thumb_ready.emit(target_path, rgb)
            except Exception:
                self._signals.thumb_ready.emit(target_path, None)

        threading.Thread(target=_load_thumb, args=(path_str, req_id), daemon=True).start()

    def _on_thumb_ready(self, path_str: str, rgb_img) -> None:
        if self._selected_photo_path() != path_str:
            return
        if rgb_img is None:
            self.preview_img_lbl.setText("无法读取内嵌预览")
            return
        h, w, ch = rgb_img.shape
        qimg = QImage(rgb_img.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.preview_img_lbl.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_img_lbl.setPixmap(pix)

    def _on_table_double_click(self, _row: int, _col: int) -> None:
        self._open_selected_in_frv()

    def _open_selected_in_frv(self) -> None:
        path_str = self._selected_photo_path()
        if not path_str or not self.frv_prefs.frv_exe:
            return
        subprocess.Popen([self.frv_prefs.frv_exe, path_str])

    # ------------------------------------------------------------------
    # Actions & Worker Threads
    # ------------------------------------------------------------------
    def _browse_folder(self) -> None:
        start = self.folder_edit.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "选择索尼 .ARW 照片文件夹", start)
        if chosen:
            self.folder_edit.setText(chosen)
            self._try_load_cached_features(silent=True)

    def _open_in_frv(self) -> None:
        folder = self.folder_edit.text().strip()
        if not self.frv_prefs.frv_exe:
            QMessageBox.information(self, "未找到 FastRawViewer", "未检测到 FastRawViewer.exe 安装路径。")
            return
        cmd = [self.frv_prefs.frv_exe]
        if folder and Path(folder).exists():
            cmd.append(folder)
        subprocess.Popen(cmd)

    def _register_ctx(self) -> None:
        try:
            register_context_menu()
            self._append_log("已安装 Windows 文件夹右键菜单。")
            QMessageBox.information(self, "安装成功", "已添加文件夹右键菜单「用 AeroCull 初筛飞机照片 (.ARW)」。")
        except Exception as exc:
            QMessageBox.warning(self, "安装失败", str(exc))

    def _unregister_ctx(self) -> None:
        try:
            unregister_context_menu()
            self._append_log("已卸载 Windows 文件夹右键菜单。")
            QMessageBox.information(self, "卸载成功", "已移除文件夹右键菜单。")
        except Exception as exc:
            QMessageBox.warning(self, "卸载失败", str(exc))

    def _set_running(self, running: bool) -> None:
        self.scan_btn.setEnabled(not running)
        self.rescore_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)

    def _validate_folder(self) -> Optional[Path]:
        txt = self.folder_edit.text().strip()
        if not txt:
            QMessageBox.warning(self, "未选择目录", "请先选择或拖放一个包含 .ARW 文件的文件夹。")
            return None
        p = Path(txt)
        if not p.exists() or not p.is_dir():
            QMessageBox.warning(self, "目录无效", f"目录不存在：{p}")
            return None
        return p

    def _start_scan(self) -> None:
        folder = self._validate_folder()
        if not folder:
            return
        self._launch_worker(folder, self.build_config(), rescore_only=False)

    def _start_rescore(self) -> None:
        folder = self._validate_folder()
        if not folder:
            return
        self._launch_worker(folder, self.build_config(), rescore_only=True)

    def _launch_worker(self, folder: Path, cfg: CullConfig, rescore_only: bool) -> None:
        self._cancel_event = threading.Event()
        self._set_running(True)
        self.progress_bar.setValue(0)
        if not rescore_only:
            self.btn_view_console.setChecked(True)
            self.left_stack.setCurrentIndex(1)

        action = (
            "缓存秒级重写 .xmp"
            if rescore_only
            else f"两阶段扫描 (mode={cfg.decode_mode}, model={cfg.model_name}, imgsz={cfg.imgsz})"
        )
        self._append_log(f"开始{action}: {folder}")

        def _run() -> None:
            try:
                if rescore_only:
                    summary = rescore_from_cache(
                        folder=folder,
                        cfg=cfg,
                        frv_prefs=self.frv_prefs,
                        progress_cb=lambda u: self._signals.progress.emit(u),
                        cancel_event=self._cancel_event,
                    )
                else:
                    summary = run_scan_pipeline(
                        folder=folder,
                        cfg=cfg,
                        frv_prefs=self.frv_prefs,
                        progress_cb=lambda u: self._signals.progress.emit(u),
                        cancel_event=self._cancel_event,
                    )
                self._signals.finished.emit(summary)
            except Exception as exc:
                self._signals.error.emit(str(exc))

        self._worker_thread = threading.Thread(target=_run, daemon=True)
        self._worker_thread.start()

    def _cancel_run(self) -> None:
        if self._cancel_event:
            self._cancel_event.set()
            self.status_lbl.setText("正在安全停止并保存已完成缓存...")

    def _on_progress(self, upd: ProgressUpdate) -> None:
        if upd.total > 0:
            pct = int(round(100.0 * upd.done / upd.total))
            self.progress_bar.setValue(max(0, min(100, pct)))
        if upd.vram_mb > 0 and upd.device_label:
            short = upd.device_label.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
            self.gpu_badge.setText(f"{short} · {upd.vram_mb}MB")
        extra = ""
        if upd.rate_fps > 0:
            extra = f"  |  {upd.rate_fps:.1f} 张/秒  预计剩余 {upd.eta_sec:.0f}s"
        self.status_lbl.setText(upd.message + extra)

        if any(upd.counts.values()):
            self._update_telemetry(upd.counts, sum(upd.counts.values()))

    def _on_finished(self, summary: RunSummary) -> None:
        self._set_running(False)
        self._update_telemetry(summary.counts, summary.total_files, is_live_preview=False)

        if not summary.cancelled and summary.total_files > 0:
            self.progress_bar.setValue(100)

        self._append_log(
            f"完成 ({summary.elapsed_sec:.1f}s) | 总计 {summary.total_files} 张 "
            f"(新分析 {summary.analyzed_now}, 缓存 {summary.from_cache}, LibRaw精算 {summary.stage2_refined})\n"
            f"  选片：3★精选 {summary.counts['best']} / 2★保底 {summary.counts['backup']} / "
            f"1★备选 {summary.counts['focus_ok']} / 0★未选 {summary.counts['reject']}\n"
            f"  .xmp：新建 {summary.xmp_created}, 更新 {summary.xmp_updated}, 保护跳过 {summary.xmp_skipped}"
            + (f", 试跑模拟 {summary.xmp_dry_run}" if summary.xmp_dry_run else "")
        )
        self._try_load_cached_features(silent=True)
        if not summary.cancelled and self._cached_features:
            self.btn_view_photos.setChecked(True)
            self.left_stack.setCurrentIndex(0)

    def _on_error(self, err: str) -> None:
        self._set_running(False)
        self._append_log(f"[错误] {err}")
        QMessageBox.critical(self, "运行出错", err)

    def _append_log(self, text: str) -> None:
        self.log_box.append(text)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if urls:
            p = Path(urls[0].toLocalFile())
            if p.is_file():
                p = p.parent
            if p.is_dir():
                self.folder_edit.setText(str(p))
                self._try_load_cached_features(silent=True)


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    initial_folder = args[0] if args else None
    app = QApplication(sys.argv)
    app.setStyleSheet(DARKROOM_QSS)
    win = AeroCullWindow(initial_folder=initial_folder)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
