"""Lightweight personal aviation culling preference model trained from user's FastRawViewer .xmp ratings."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import math
import os

import numpy as np

from .burst import group_bursts
from .cache import FeatureCache, PhotoFeatures
from .config import FRVPreferences, detect_frv_preferences
from .xmp_writer import read_xmp_state

FEATURE_NAMES: List[str] = [
    "log_focus",
    "log_interior",
    "acutance",
    "log_span",
    "log_area",
    "center_score",
    "is_clipped",
    "log_aircraft_count",
    "confidence",
]


def default_personal_model_path() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
    d = base / "AeroCull"
    d.mkdir(parents=True, exist_ok=True)
    return d / "personal_model.json"


@dataclass
class PersonalPreferenceModel:
    """L2-regularized logistic scorer trained on a photographer's own FastRawViewer picks."""

    feature_names: List[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    means: List[float] = field(default_factory=list)
    stds: List[float] = field(default_factory=list)
    weights: List[float] = field(default_factory=list)
    bias: float = 0.0
    source_folder: str = ""
    trained_at: str = ""
    n_total: int = 0
    n_positive: int = 0
    n_negative: int = 0
    cv_auc: float = 0.0

    @property
    def is_valid(self) -> bool:
        return (
            len(self.weights) == len(FEATURE_NAMES)
            and len(self.means) == len(FEATURE_NAMES)
            and len(self.stds) == len(FEATURE_NAMES)
        )

    def predict_prob(self, feat: PhotoFeatures, burst_best_focus: float) -> float:
        """Return personalized keep probability in [0, 1]."""
        if not self.is_valid or not feat.has_airplane:
            return 0.0
        x = extract_feature_vector(feat, burst_best_focus)
        z = self.bias
        for xi, mu, sd, w in zip(x, self.means, self.stds, self.weights):
            z += ((xi - mu) / max(sd, 1e-6)) * w
        z = max(-20.0, min(20.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def to_dict(self) -> Dict:
        return {
            "feature_names": self.feature_names,
            "means": self.means,
            "stds": self.stds,
            "weights": self.weights,
            "bias": self.bias,
            "source_folder": self.source_folder,
            "trained_at": self.trained_at,
            "n_total": self.n_total,
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "cv_auc": self.cv_auc,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "PersonalPreferenceModel":
        return cls(
            feature_names=list(d.get("feature_names", FEATURE_NAMES)),
            means=[float(v) for v in d.get("means", [])],
            stds=[float(v) for v in d.get("stds", [])],
            weights=[float(v) for v in d.get("weights", [])],
            bias=float(d.get("bias", 0.0)),
            source_folder=str(d.get("source_folder", "")),
            trained_at=str(d.get("trained_at", "")),
            n_total=int(d.get("n_total", 0)),
            n_positive=int(d.get("n_positive", 0)),
            n_negative=int(d.get("n_negative", 0)),
            cv_auc=float(d.get("cv_auc", 0.0)),
        )

    def save(self, path: Optional[Path] = None) -> Path:
        p = path or default_personal_model_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p


def load_personal_model(path: Optional[Path] = None) -> Optional[PersonalPreferenceModel]:
    p = path or default_personal_model_path()
    if not p.exists():
        return None
    try:
        model = PersonalPreferenceModel.from_dict(json.loads(p.read_text(encoding="utf-8")))
        return model if model.is_valid else None
    except Exception:
        return None


def extract_feature_vector(feat: PhotoFeatures, burst_best_focus: float) -> List[float]:
    focus = max(0.0, feat.active_focus_score)
    interior = max(0.0, feat.s2_interior_peak if feat.has_stage2 else feat.s1_interior_peak)
    acutance = max(0.5, min(6.0, feat.active_acutance_ratio))
    span_pct = max(0.0, feat.span_ratio * 100.0)
    area_permille = max(0.0, feat.area_ratio * 1000.0)
    dist_center = math.hypot(feat.center_x - 0.5, feat.center_y - 0.5)
    center_score = max(0.0, 1.0 - dist_center)
    max_edge = max(
        feat.edge_contact_left,
        feat.edge_contact_right,
        feat.edge_contact_top,
        feat.edge_contact_bottom,
    )
    is_clipped = 1.0 if max_edge >= 0.015 else 0.0
    return [
        math.log1p(focus),
        math.log1p(interior),
        acutance,
        math.log1p(span_pct),
        math.log1p(area_permille),
        center_score,
        is_clipped,
        math.log1p(max(0, feat.aircraft_count)),
        max(0.0, min(1.0, feat.confidence)),
    ]


def _fit_l2_logistic(
    X: np.ndarray,
    y: np.ndarray,
    sample_weights: np.ndarray,
    l2_reg: float = 2.0,
    steps: int = 350,
    lr: float = 0.08,
) -> Tuple[np.ndarray, float]:
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    sw = sample_weights / max(float(np.mean(sample_weights)), 1e-8)

    for _ in range(steps):
        z = np.clip(X @ w + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) * sw
        grad_w = (X.T @ err) / n + (l2_reg / n) * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b

    return w, float(b)


def _compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Mann-Whitney U statistic
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / float(len(pos) * len(neg))


def train_personal_model_from_features(
    features: List[PhotoFeatures],
    ratings_by_path: Dict[str, Optional[int]],
    source_folder: str = "",
    burst_gap_sec: float = 1.5,
) -> PersonalPreferenceModel:
    """Train and 5-fold cross-validate a personal scorer from features + FRV manual ratings.

    Photos with manual rating >= 1 are positive examples; explicit rating == 0 receive
    higher negative weight (hard human rejections), and unrated neighbors receive standard negative weight.
    """
    groups = group_bursts(features, burst_gap_sec=burst_gap_sec)
    burst_best: Dict[str, float] = {}
    burst_has_positive: Dict[str, bool] = {}
    for g in groups:
        best = max((m.active_focus_score for m in g.members if m.has_airplane), default=1.0)
        has_pos = any((ratings_by_path.get(m.path) or 0) >= 1 for m in g.members)
        for m in g.members:
            burst_best[m.path] = max(best, 1.0)
            burst_has_positive[m.path] = has_pos

    X_rows: List[List[float]] = []
    y_rows: List[int] = []
    w_rows: List[float] = []

    for f in features:
        if not f.has_airplane:
            continue
        r = ratings_by_path.get(f.path, None)
        if r is not None and r >= 1:
            X_rows.append(extract_feature_vector(f, burst_best.get(f.path, 1.0)))
            y_rows.append(1)
            w_rows.append(2.0 if r >= 3 else (1.0 if r == 1 else 0.7))
        elif r == 0:
            # Explicit 0★ rejection is strong negative evidence
            X_rows.append(extract_feature_vector(f, burst_best.get(f.path, 1.0)))
            y_rows.append(0)
            w_rows.append(2.5)
        elif not burst_has_positive.get(f.path, False):
            # Exclude unrated sharp siblings inside a positive burst so identical burst frames aren't mislabeled bad
            X_rows.append(extract_feature_vector(f, burst_best.get(f.path, 1.0)))
            y_rows.append(0)
            w_rows.append(1.0)

    n_pos = sum(1 for v in y_rows if v == 1)
    n_neg = sum(1 for v in y_rows if v == 0)
    if n_pos < 5 or n_neg < 5:
        raise ValueError(
            f"有效标注样本不足（需要至少 5 张已打星照片和 5 张未选照片，当前正样本 {n_pos} / 负样本 {n_neg}）。"
        )

    X_raw = np.asarray(X_rows, dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.float64)
    sw = np.asarray(w_rows, dtype=np.float64)

    # Class-balance positive vs negative total weight
    pos_mask = y == 1
    neg_mask = y == 0
    sw[pos_mask] *= float(np.sum(sw[neg_mask])) / max(float(np.sum(sw[pos_mask])), 1e-6)

    means = np.mean(X_raw, axis=0)
    stds = np.std(X_raw, axis=0)
    stds = np.where(stds < 1e-6, 1.0, stds)
    X_std = (X_raw - means) / stds

    # 5-fold stratified-ish cross-validation AUC
    rng = np.random.default_rng(42)
    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(neg_mask)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    k = min(5, len(pos_idx), len(neg_idx))
    oof_scores = np.zeros(len(y), dtype=np.float64)
    pos_folds = np.array_split(pos_idx, k)
    neg_folds = np.array_split(neg_idx, k)

    for fold in range(k):
        val_idx = np.concatenate([pos_folds[fold], neg_folds[fold]])
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[val_idx] = False
        wf, bf = _fit_l2_logistic(X_std[train_mask], y[train_mask], sw[train_mask], l2_reg=4.0)
        oof_scores[val_idx] = X_std[val_idx] @ wf + bf

    cv_auc = _compute_roc_auc(y, oof_scores)

    # Fit final model on full dataset
    w_final, b_final = _fit_l2_logistic(X_std, y, sw, l2_reg=4.0)

    return PersonalPreferenceModel(
        feature_names=list(FEATURE_NAMES),
        means=[round(float(v), 6) for v in means],
        stds=[round(float(v), 6) for v in stds],
        weights=[round(float(v), 6) for v in w_final],
        bias=round(float(b_final), 6),
        source_folder=source_folder,
        trained_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        n_total=len(y_rows),
        n_positive=n_pos,
        n_negative=n_neg,
        cv_auc=round(float(cv_auc), 4),
    )


def train_personal_model_from_folder(
    folder: Path,
    recursive: bool = True,
    frv_prefs: Optional[FRVPreferences] = None,
    cache_db_path: Optional[Path] = None,
    save_path: Optional[Path] = None,
    burst_gap_sec: float = 1.5,
) -> PersonalPreferenceModel:
    """Train and persist personal model using cached features + existing FastRawViewer .xmp ratings."""
    prefs = frv_prefs or detect_frv_preferences()
    root = folder.resolve()

    with FeatureCache(cache_db_path) as cache:
        cached = cache.load_for_folder(root, recursive=recursive)
    features = [f for f in cached if Path(f.path).exists()]
    if not features:
        raise ValueError(
            "该目录暂无本地特征缓存。请先对该目录执行一次扫描（默认不覆写已有 .xmp），再点击训练个人模型。"
        )

    ratings_by_path: Dict[str, Optional[int]] = {}
    for f in features:
        xmp_path = prefs.xmp_path_for(Path(f.path))
        if xmp_path.exists():
            st = read_xmp_state(xmp_path)
            ratings_by_path[f.path] = st.rating if st.rating is not None else 0
        else:
            ratings_by_path[f.path] = None

    model = train_personal_model_from_features(
        features=features,
        ratings_by_path=ratings_by_path,
        source_folder=str(root),
        burst_gap_sec=burst_gap_sec,
    )
    model.save(save_path)
    return model
