"""Benchmark candidate local vision models on CUDA.

Measures:
- CUDA availability, per-model VRAM footprint, and inference latency (ms/frame)
- False positive check on negative desk photos (no cats present)
- Recall check on positive cat photos
"""

from __future__ import annotations

import argparse
import gc
import glob
from pathlib import Path
import time

import cv2
import torch
from ultralytics import RTDETR, YOLO

from cat_desk_detector.config import default_desk_polygon, default_inference_crop
from cat_desk_detector.detector import disable_ultralytics_analytics
from cat_desk_detector.geometry import (
    build_polygon_mask,
    crop_frame,
    map_crop_box_to_full_norm,
    score_box_desk_overlap,
)


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES = [
    ("yolo11s", "yolo11s.pt", "yolo"),
    ("yolo11m", "yolo11m.pt", "yolo"),
    ("yolo11m-seg", "yolo11m-seg.pt", "yolo"),
    ("yolo26m", "yolo26m.pt", "yolo"),
    ("rtdetr-l", "rtdetr-l.pt", "rtdetr"),
]


def load_model(weights_name: str, kind: str):
    weight_path = str(MODELS_DIR / weights_name)
    if kind == "rtdetr":
        return RTDETR(weight_path)
    return YOLO(weight_path)


def run_benchmark(negatives_glob: str, positives_glob: str | None) -> None:
    disable_ultralytics_analytics()
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    desk_photos = sorted(glob.glob(negatives_glob))
    cat_photos = sorted(glob.glob(positives_glob)) if positives_glob else []
    if not desk_photos:
        raise SystemExit(f"No negative desk photos matched: {negatives_glob}")
    print(f"Desk photos (negative set): {len(desk_photos)}")
    print(f"Cat photos (positive set): {len(cat_photos)}")

    crop_cfg = default_inference_crop()
    desk_poly = default_desk_polygon()
    poly_mask = build_polygon_mask(desk_poly)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for name, weights, kind in CANDIDATES:
        print(f"\n=== {name} ({weights}) ===")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        try:
            model = load_model(weights, kind)
        except Exception as exc:
            print(f"  SKIP/ERROR loading {name}: {exc}")
            continue

        img0 = cv2.imread(desk_photos[0])
        cropped0, _ = crop_frame(img0, crop_cfg)
        _ = model.predict(cropped0, imgsz=640, conf=0.10, device=device, verbose=False)
        if device == "cuda":
            torch.cuda.synchronize()
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            alloc_vram_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        else:
            peak_vram_mb = alloc_vram_mb = 0.0

        t0 = time.perf_counter()
        for _ in range(15):
            _ = model.predict(cropped0, imgsz=640, conf=0.10, device=device, verbose=False)
        if device == "cuda":
            torch.cuda.synchronize()
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 15.0

        print(f"  Latency: {avg_ms:.1f} ms/frame | VRAM alloc: {alloc_vram_mb:.0f} MB (peak {peak_vram_mb:.0f} MB)")

        fp_notes = []
        for p in desk_photos:
            frame = cv2.imread(p)
            fh, fw = frame.shape[:2]
            cropped, crop_px = crop_frame(frame, crop_cfg)
            res = model.predict(cropped, imgsz=640, conf=0.10, device=device, verbose=False)[0]
            for box in res.boxes:
                cls_id = int(box.cls.item())
                label = res.names[cls_id]
                conf = float(box.conf.item())
                if label == "cat":
                    bn = map_crop_box_to_full_norm(tuple(box.xyxy[0].tolist()), crop_px, fw, fh)
                    ov = score_box_desk_overlap(bn, desk_poly, poly_mask=poly_mask)
                    fp_notes.append(f"{Path(p).name}: cat conf={conf:.2f} in_desk={ov.in_desk} ov={ov.bottom_band_overlap}")
        print(f"  Desk photo cat FPs (conf>=0.10): {fp_notes if fp_notes else 'NONE (0 false positives!)'}")

        if cat_photos:
            pos_notes = []
            for p in cat_photos:
                frame = cv2.imread(p)
                res = model.predict(frame, imgsz=640, conf=0.10, device=device, verbose=False)[0]
                cats = [
                    round(float(box.conf.item()), 2)
                    for box in res.boxes
                    if res.names[int(box.cls.item())] == "cat"
                ]
                pos_notes.append(f"{Path(p).stem}={cats}")
            print(f"  Cat photo recall: {', '.join(pos_notes)}")

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark local vision models on desk and cat photos.")
    parser.add_argument("--negatives", required=True, help="Glob pattern for negative (no-cat) desk photos.")
    parser.add_argument("--positives", default=None, help="Optional glob pattern for positive cat photos.")
    args = parser.parse_args()
    run_benchmark(args.negatives, args.positives)


if __name__ == "__main__":
    main()
