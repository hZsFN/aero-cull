"""GPU-accelerated wing-surface vapor / LERX vortex detector using CLIP on tight aircraft crops."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple
import json
import os

import cv2
import numpy as np
from PIL import Image
import torch

from .config import default_model_dir

POSITIVE_VAPOR_PROMPTS = [
    "a fighter jet pulling white aerodynamic vapor condensation cloud over its wings",
    "military jet aircraft with thick white wing surface condensation mist and LERX vortex",
    "close-up photo of a fighter plane with white condensation vapor fog across the wings",
    "fighter jet doing high-G turn with white vapor trails streaming over the wing surface",
]

NEGATIVE_VAPOR_PROMPTS = [
    "a fighter jet flying in clear overcast grey sky with no wing vapor",
    "aerobatic jet team trailing colored red or yellow smoke from the tail",
    "a military fighter jet parked on the airport runway tarmac",
    "a clean jet aircraft with white paint stripes and sharp wings without condensation cloud",
    "a blurry out-of-focus close-up of a dark wing corner against grey sky",
    "a faint dim airplane silhouette lost inside uniform grey fog",
]


def crop_aircraft_for_vapor(
    image_bgr: np.ndarray,
    bbox_norm: Tuple[float, float, float, float],
    pad_frac: float = 0.14,
) -> Optional[Image.Image]:
    """Extract a padded RGB PIL crop around the primary aircraft for CLIP vapor classification."""
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_norm
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0.01 or bh <= 0.01:
        return None

    # Expand proportionally around the aircraft so wingtip & trailing vortices stay inside the crop
    pad_x = max(0.02, bw * pad_frac)
    pad_y = max(0.02, bh * pad_frac)
    px1 = max(0, int(round((x1 - pad_x) * w)))
    py1 = max(0, int(round((y1 - pad_y) * h)))
    px2 = min(w, int(round((x2 + pad_x) * w)))
    py2 = min(h, int(round((y2 + pad_y) * h)))

    cw = px2 - px1
    ch = py2 - py1
    if cw < 48 or ch < 48:
        return None

    crop = image_bgr[py1:py2, px1:px2]
    # Resize large crops quickly before converting to RGB PIL
    if max(cw, ch) > 384:
        scale = 384.0 / float(max(cw, ch))
        crop = cv2.resize(
            crop,
            (max(32, int(round(cw * scale))), max(32, int(round(ch * scale)))),
            interpolation=cv2.INTER_LINEAR,
        )
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


class WingVaporDetector:
    """Fast batched GPU CLIP classifier detecting aerodynamic wing-surface vapor / LERX vortices."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: Optional[str] = None,
    ) -> None:
        import open_clip

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        cache_dir = default_model_dir() / "open_clip"
        cache_dir.mkdir(parents=True, exist_ok=True)

        local_openai_pt = cache_dir / "ViT-B-32-openai.pt"
        local_state_pt = cache_dir / "ViT-B-32-openai-clean.pt"
        if (
            model_name == "ViT-B-32"
            and pretrained == "openai"
            and local_openai_pt.exists()
            and local_openai_pt.stat().st_size > 100_000_000
        ):
            # Convert OpenAI TorchScript archive once into a clean state_dict for PyTorch 2.6+ weights_only=True
            if not local_state_pt.exists():
                jit_m = torch.jit.load(str(local_openai_pt), map_location="cpu")
                sd = jit_m.state_dict()
                for meta_k in ("input_resolution", "context_length", "vocab_size"):
                    sd.pop(meta_k, None)
                torch.save(sd, str(local_state_pt))
                del jit_m, sd
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_name,
                pretrained=str(local_state_pt),
                cache_dir=str(cache_dir),
                device=self.device,
            )
        else:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
                cache_dir=str(cache_dir),
                device=self.device,
            )
        self.model.eval()
        tokenizer = open_clip.get_tokenizer(model_name)

        with torch.no_grad():
            pos_tokens = tokenizer(POSITIVE_VAPOR_PROMPTS).to(self.device)
            neg_tokens = tokenizer(NEGATIVE_VAPOR_PROMPTS).to(self.device)

            pos_emb = self.model.encode_text(pos_tokens)
            pos_emb = pos_emb / pos_emb.norm(dim=-1, keepdim=True)
            neg_emb = self.model.encode_text(neg_tokens)
            neg_emb = neg_emb / neg_emb.norm(dim=-1, keepdim=True)

            self._pos_emb = pos_emb  # (P, D)
            self._neg_emb = neg_emb  # (N, D)

        # Load calibrated 512-dim CLIP linear probe (or visual prototypes fallback) if present
        self._probe_w: Optional[torch.Tensor] = None
        self._probe_b: float = 0.0
        self._pos_proto: Optional[torch.Tensor] = None
        self._neg_proto: Optional[torch.Tensor] = None
        probe_path = Path(__file__).parent / "data" / "vapor_probe.json"
        if probe_path.exists():
            try:
                data = json.loads(probe_path.read_text(encoding="utf-8"))
                if "weights" in data and "bias" in data:
                    self._probe_w = torch.tensor(
                        data["weights"], device=self.device, dtype=torch.float32
                    )
                    self._probe_b = float(data["bias"])
                elif "pos_proto" in data and "neg_proto" in data:
                    self._pos_proto = torch.tensor(
                        data["pos_proto"], device=self.device, dtype=torch.float32
                    )
                    self._neg_proto = torch.tensor(
                        data["neg_proto"], device=self.device, dtype=torch.float32
                    )
            except Exception:
                self._probe_w = None
                self._pos_proto = None
                self._neg_proto = None

    def score_crops(self, crops: List[Optional[Image.Image]]) -> List[float]:
        """Return wing-vapor probability score in [0.0, 100.0] for each aircraft crop."""
        scores = [0.0] * len(crops)
        valid_indices = [i for i, c in enumerate(crops) if c is not None]
        if not valid_indices:
            return scores

        tensors = torch.stack([self.preprocess(crops[i]) for i in valid_indices]).to(self.device)
        with torch.no_grad():
            img_emb = self.model.encode_image(tensors)
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)

            if self._probe_w is not None:
                logits = (img_emb @ self._probe_w) + self._probe_b
                probs = torch.sigmoid(logits).detach().cpu().numpy()
            else:
                pos_sims = img_emb @ self._pos_emb.T
                neg_sims = img_emb @ self._neg_emb.T
                pos_score = torch.topk(pos_sims, k=min(2, pos_sims.shape[1]), dim=1).values.mean(dim=1)
                neg_score = torch.max(neg_sims, dim=1).values
                txt_margin = pos_score - neg_score
                if self._pos_proto is not None and self._neg_proto is not None:
                    vis_margin = (img_emb @ self._pos_proto) - (img_emb @ self._neg_proto)
                    combined = 0.35 * txt_margin + 0.65 * vis_margin
                    probs = torch.sigmoid(combined * 26.0).detach().cpu().numpy()
                else:
                    probs = torch.sigmoid(txt_margin * 38.0).detach().cpu().numpy()

        for idx, prob in zip(valid_indices, probs):
            scores[idx] = round(float(prob) * 100.0, 1)
        return scores
