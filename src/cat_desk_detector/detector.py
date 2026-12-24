"""Local vision model wrapper supporting Ultralytics YOLO (det/seg) and RT-DETR."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import time
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from ultralytics import RTDETR, YOLO, settings as ultralytics_settings

from .config import DetectorConfig, ModelSpec, PointNorm, ZoneConfig
from .geometry import (
    build_polygon_mask,
    crop_frame,
    map_crop_box_to_full_norm,
    score_box_desk_overlap,
)


logger = logging.getLogger(__name__)

# COCO labels we track for diagnostics; only "cat" triggers desk alerts.
CAT_LABEL = "cat"
DIAGNOSTIC_LABELS = {"cat", "person", "dog", "teddy bear"}

_ANALYTICS_DISABLED = False


def disable_ultralytics_analytics() -> None:
    """Ensure Ultralytics telemetry/analytics sync is turned off for local-only operation."""
    global _ANALYTICS_DISABLED
    if _ANALYTICS_DISABLED:
        return
    try:
        if ultralytics_settings.get("sync", True):
            ultralytics_settings.update({"sync": False})
            logger.info("Disabled Ultralytics analytics sync.")
    except Exception as exc:
        logger.warning("Could not update Ultralytics sync setting: %s", exc)
    _ANALYTICS_DISABLED = True


@dataclass(frozen=True)
class Detection:
    """Single object detection mapped to full-frame normalized coordinates."""

    label: str
    confidence: float
    bbox_norm: tuple[float, float, float, float]
    in_desk: bool
    bottom_center_inside: bool
    bottom_band_overlap: float
    full_box_overlap: float
    mask_overlap: float | None = None
    zones: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "bbox_norm": [round(v, 4) for v in self.bbox_norm],
            "in_desk": self.in_desk,
            "bottom_center_inside": self.bottom_center_inside,
            "bottom_band_overlap": self.bottom_band_overlap,
            "full_box_overlap": self.full_box_overlap,
            "mask_overlap": self.mask_overlap,
            "zones": list(self.zones),
        }


@dataclass(frozen=True)
class ModelInferenceResult:
    """Inference output from one local model on a single frame."""

    model_name: str
    device: str
    latency_ms: float
    cat_detections: tuple[Detection, ...] = field(default_factory=tuple)
    other_detections: tuple[Detection, ...] = field(default_factory=tuple)
    max_desk_cat_conf: float = 0.0
    max_any_cat_conf: float = 0.0
    active_zones: tuple[str, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "device": self.device,
            "latency_ms": round(self.latency_ms, 2),
            "max_desk_cat_conf": round(self.max_desk_cat_conf, 4),
            "max_any_cat_conf": round(self.max_any_cat_conf, 4),
            "desk_cat_count": sum(1 for d in self.cat_detections if d.in_desk),
            "active_zones": list(self.active_zones),
            "cat_detections": [d.to_dict() for d in self.cat_detections],
            "other_detections": [d.to_dict() for d in self.other_detections],
        }


def enhance_low_light_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """Gentle CLAHE on lightness channel to help dark cats stand out on a black desk."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def get_cuda_vram_stats() -> dict[str, float | bool | str]:
    """Return current CUDA VRAM usage for diagnostics and gaming headroom monitoring."""
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    allocated = torch.cuda.memory_allocated() / (1024 * 1024)
    reserved = torch.cuda.memory_reserved() / (1024 * 1024)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    return {
        "cuda_available": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "process_allocated_mb": round(allocated, 1),
        "process_reserved_mb": round(reserved, 1),
        "gpu_free_mb": round(free_bytes / (1024 * 1024), 1),
        "gpu_total_mb": round(total_bytes / (1024 * 1024), 1),
    }


class LocalVisionModel:
    """Wraps a single Ultralytics YOLO or RT-DETR model."""

    def __init__(self, spec: ModelSpec, models_dir: Path) -> None:
        disable_ultralytics_analytics()
        self.spec = spec
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        if spec.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"Model '{spec.name}' requested device='cuda', but CUDA is unavailable. "
                "Refusing silent CPU fallback (explicitly set device='cpu' in config if desired)."
            )
        self.device = spec.device
        weight_path = self.models_dir / spec.weights
        is_rtdetr = "rtdetr" in spec.weights.lower()
        self._model = RTDETR(str(weight_path)) if is_rtdetr else YOLO(str(weight_path))

    def predict(
        self,
        frame_bgr: np.ndarray,
        cfg: DetectorConfig,
        desk_mask: np.ndarray | None = None,
        extra_zone_masks: dict[str, np.ndarray] | None = None,
    ) -> ModelInferenceResult:
        """Run inference on full frame or configured desk crop and score desk overlap."""
        full_h, full_w = frame_bgr.shape[:2]
        if cfg.use_inference_crop:
            infer_img, crop_px = crop_frame(frame_bgr, cfg.inference_crop)
            crop_bottom_y: float | None = crop_px[3] / float(full_h)
        else:
            infer_img = frame_bgr
            crop_px = (0, 0, full_w, full_h)
            crop_bottom_y = None

        if cfg.enhance_low_light:
            infer_img = enhance_low_light_frame(infer_img)

        t0 = time.perf_counter()
        results = self._model.predict(
            infer_img,
            imgsz=self.spec.imgsz,
            conf=self.spec.min_confidence,
            device=self.device,
            verbose=False,
        )
        if self.device == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        res = results[0]
        poly_mask = desk_mask if desk_mask is not None else build_polygon_mask(cfg.desk_polygon)
        zone_masks = extra_zone_masks or {
            z.name: build_polygon_mask(z.points) for z in cfg.extra_zones
        }

        seg_masks_raw = None
        if getattr(res, "masks", None) is not None and res.masks is not None:
            seg_masks_raw = res.masks.data.cpu().numpy()

        cat_dets: list[Detection] = []
        other_dets: list[Detection] = []
        max_desk_cat_conf = 0.0
        max_any_cat_conf = 0.0
        active_zones: set[str] = set()

        crop_x1, crop_y1, crop_x2, crop_y2 = crop_px
        crop_w = max(1, crop_x2 - crop_x1)
        crop_h = max(1, crop_y2 - crop_y1)

        for idx, box in enumerate(res.boxes):
            cls_id = int(box.cls.item())
            label = str(res.names[cls_id])
            if label not in DIAGNOSTIC_LABELS:
                continue
            conf = float(box.conf.item())
            box_xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
            bbox_norm = map_crop_box_to_full_norm(box_xyxy, crop_px, full_w, full_h)

            seg_full = None
            if seg_masks_raw is not None and idx < len(seg_masks_raw):
                gh, gw = poly_mask.shape
                seg_crop = cv2.resize(
                    (seg_masks_raw[idx] > 0.5).astype(np.uint8),
                    (
                        max(1, int(round(crop_w * gw / full_w))),
                        max(1, int(round(crop_h * gh / full_h))),
                    ),
                    interpolation=cv2.INTER_NEAREST,
                )
                seg_full = np.zeros((gh, gw), dtype=np.uint8)
                gx1 = max(0, min(gw - 1, int(round(crop_x1 * gw / full_w))))
                gy1 = max(0, min(gh - 1, int(round(crop_y1 * gh / full_h))))
                sh, sw = seg_crop.shape
                ey = min(gh, gy1 + sh)
                ex = min(gw, gx1 + sw)
                seg_full[gy1:ey, gx1:ex] = seg_crop[: ey - gy1, : ex - gx1]

            overlap = score_box_desk_overlap(
                bbox_norm=bbox_norm,
                polygon=cfg.desk_polygon,
                min_overlap=cfg.min_desk_overlap,
                poly_mask=poly_mask,
                seg_mask_full=seg_full,
                crop_bottom_y=crop_bottom_y,
            )

            matched_zones: list[str] = []
            if overlap.in_desk:
                matched_zones.append("desk")
            for zname, zmask in zone_masks.items():
                zov = score_box_desk_overlap(
                    bbox_norm=bbox_norm,
                    polygon=(),
                    min_overlap=cfg.min_desk_overlap,
                    poly_mask=zmask,
                    seg_mask_full=seg_full,
                    crop_bottom_y=crop_bottom_y,
                )
                if zov.in_desk:
                    matched_zones.append(zname)

            det = Detection(
                label=label,
                confidence=conf,
                bbox_norm=bbox_norm,
                in_desk=overlap.in_desk,
                bottom_center_inside=overlap.bottom_center_inside,
                bottom_band_overlap=overlap.bottom_band_overlap,
                full_box_overlap=overlap.full_box_overlap,
                mask_overlap=overlap.mask_overlap,
                zones=tuple(matched_zones),
            )

            if label == CAT_LABEL:
                cat_dets.append(det)
                max_any_cat_conf = max(max_any_cat_conf, conf)
                if det.in_desk:
                    max_desk_cat_conf = max(max_desk_cat_conf, conf)
                    active_zones.update(matched_zones)
            else:
                other_dets.append(det)

        cat_dets.sort(key=lambda d: d.confidence, reverse=True)
        other_dets.sort(key=lambda d: d.confidence, reverse=True)
        return ModelInferenceResult(
            model_name=self.spec.name,
            device=self.device,
            latency_ms=latency_ms,
            cat_detections=tuple(cat_dets),
            other_detections=tuple(other_dets),
            max_desk_cat_conf=max_desk_cat_conf,
            max_any_cat_conf=max_any_cat_conf,
            active_zones=tuple(sorted(active_zones)),
        )


def build_zone_masks(zones: Sequence[ZoneConfig]) -> dict[str, np.ndarray]:
    return {z.name: build_polygon_mask(z.points) for z in zones}


def build_desk_mask(polygon: Sequence[PointNorm]) -> np.ndarray:
    return build_polygon_mask(polygon)
