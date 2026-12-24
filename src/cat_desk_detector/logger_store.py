"""Local JSONL event & multi-model comparison logger with mandatory monitor-masked snapshots."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any, Literal
import uuid

import cv2
import numpy as np

from .config import DetectorConfig
from .detector import ModelInferenceResult
from .geometry import apply_privacy_masks, is_aspect_mismatch, norm_points_to_px
from .notifiers import DeliveryResult
from .state_machine import StateTransition


logger = logging.getLogger(__name__)
ReviewLabel = Literal["true_positive", "false_positive", "missed_cat", "uncertain"]

# Matches "<YYYYMMDD>_<HHMMSS>_<reason>_<10hexid>_<annot|clean>.jpg"
_SNAP_ID_RE = re.compile(r"_([0-9a-f]{10})_(?:annot|clean)\.jpg$")

# Distinct BGR colors per model when drawing comparison overlays
_MODEL_COLORS = [
    (40, 220, 90),   # green
    (255, 190, 40),  # cyan/blue-ish
    (50, 140, 255),  # orange
    (230, 80, 230),  # magenta
]


def draw_comparison_overlay(
    frame_bgr: np.ndarray,
    cfg: DetectorConfig,
    model_results: list[ModelInferenceResult],
    mask_monitors: bool = True,
) -> np.ndarray:
    """Render privacy masks, desk polygon, and per-model cat bounding boxes."""
    out = apply_privacy_masks(frame_bgr, cfg.privacy_masks) if mask_monitors else frame_bgr.copy()
    h, w = out.shape[:2]

    poly_pts = norm_points_to_px(cfg.desk_polygon, w, h)
    cv2.polylines(out, [poly_pts], isClosed=True, color=(0, 255, 255), thickness=2)

    for idx, res in enumerate(model_results):
        color = _MODEL_COLORS[idx % len(_MODEL_COLORS)]
        for det in res.cat_detections:
            x1, y1, x2, y2 = det.bbox_norm
            px1, py1 = int(round(x1 * w)), int(round(y1 * h))
            px2, py2 = int(round(x2 * w)), int(round(y2 * h))
            thickness = 3 if det.in_desk else 1
            cv2.rectangle(out, (px1, py1), (px2, py2), color, thickness)
            tag = f"{res.model_name}: {det.confidence:.2f}{' DESK' if det.in_desk else ' off'}"
            ty = max(18, py1 - 6 - idx * 18)
            cv2.putText(
                out,
                tag,
                (px1, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

    return out


def _extract_snapshot_id(filename: str) -> str | None:
    m = _SNAP_ID_RE.search(filename)
    return m.group(1) if m else None


class DetectionLoggerStore:
    """Persists events, multi-model comparisons, monitor-masked snapshots, and review labels."""

    def __init__(self, data_dir: Path, recent_cache_size: int = 500) -> None:
        self.data_dir = data_dir
        self.snapshots_dir = data_dir / "snapshots"
        self.events_path = data_dir / "events.jsonl"
        self.comparisons_path = data_dir / "comparisons.jsonl"
        self.labels_path = data_dir / "labels.json"

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._labels: dict[str, dict[str, Any]] = self._load_labels()
        self._labels_version: int = 0
        self._comparison_ids: set[str] = set()
        self._recent_comparisons: deque[dict[str, Any]] = deque(maxlen=recent_cache_size)
        self._load_existing_comparisons()
        self._summary_cache_key: tuple[int, int, int, float] | None = None
        self._summary_cache_val: dict[str, Any] | None = None

    def _load_labels(self) -> dict[str, dict[str, Any]]:
        if not self.labels_path.exists():
            return {}
        return json.loads(self.labels_path.read_text(encoding="utf-8", errors="replace"))

    def _save_labels(self) -> None:
        tmp = self.labels_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._labels, indent=2), encoding="utf-8")
        os.replace(tmp, self.labels_path)
        self._labels_version += 1

    def _iter_jsonl_safe(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for lineno, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    if isinstance(obj, dict):
                        records.append(obj)
                except json.JSONDecodeError as exc:
                    logger.warning("Skipping corrupt JSONL line %d in %s: %s", lineno, path.name, exc)
        return records

    def _load_existing_comparisons(self) -> None:
        for rec in self._iter_jsonl_safe(self.comparisons_path):
            rid = rec.get("id")
            if isinstance(rid, str):
                self._comparison_ids.add(rid)
            self._recent_comparisons.append(rec)

    def _ensure_trailing_newline(self, path: Path) -> None:
        """Guarantee a torn final line without trailing newline never glues onto the next record."""
        if not path.exists():
            return
        size = path.stat().st_size
        if size == 0:
            return
        with path.open("rb+") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                fh.seek(0, os.SEEK_END)
                fh.write(b"\n")

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        self._ensure_trailing_newline(path)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def save_snapshot(
        self,
        record_id: str,
        frame_bgr: np.ndarray,
        cfg: DetectorConfig,
        model_results: list[ModelInferenceResult],
        prefix: str = "cmp",
    ) -> tuple[str, str]:
        """Save annotated and clean JPEGs after verifying frame aspect ratio."""
        if is_aspect_mismatch(frame_bgr, cfg.camera_width, cfg.camera_height):
            h, w = frame_bgr.shape[:2]
            raise RuntimeError(
                f"Refusing to save snapshot with misaligned aspect ratio ({w}x{h} vs {cfg.camera_width}x{cfg.camera_height})."
            )

        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_prefix = re.sub(r"[^a-zA-Z0-9_-]", "", prefix)[:16] or "cmp"
        annotated_name = f"{ts_str}_{safe_prefix}_{record_id}_annot.jpg"
        clean_name = f"{ts_str}_{safe_prefix}_{record_id}_clean.jpg"

        h, w = frame_bgr.shape[:2]
        if w > 1280:
            scale = 1280.0 / w
            work = cv2.resize(frame_bgr, (1280, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            work = frame_bgr

        mask_on = bool(cfg.mask_monitors and cfg.privacy_masks)
        annotated = draw_comparison_overlay(work, cfg, model_results, mask_monitors=mask_on)
        clean_img = apply_privacy_masks(work, cfg.privacy_masks) if mask_on else work

        annot_path = self.snapshots_dir / annotated_name
        clean_path = self.snapshots_dir / clean_name
        ok1 = cv2.imwrite(str(annot_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        ok2 = cv2.imwrite(str(clean_path), clean_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok1 or not ok2:
            raise RuntimeError(
                f"Failed to write snapshot JPEGs to {self.snapshots_dir} (annot={ok1}, clean={ok2})."
            )
        return annotated_name, clean_name

    def log_transition(
        self,
        transition: StateTransition,
        primary_result: ModelInferenceResult,
        deliveries: list[DeliveryResult] | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist a transition immediately so shadow model or network failures never lose events."""
        rec_id = event_id or uuid.uuid4().hex[:10]
        record = {
            "id": rec_id,
            "timestamp": datetime.fromtimestamp(transition.timestamp_wall, tz=timezone.utc)
            .astimezone()
            .isoformat(),
            "event": transition.event,
            "confidence": transition.confidence,
            "peak_confidence": transition.peak_confidence,
            "duration_seconds": transition.duration_seconds,
            "zones": list(transition.zones),
            "model": primary_result.model_name,
            "deliveries": [d.to_dict() for d in (deliveries or [])],
        }
        with self._lock:
            self._append_jsonl(self.events_path, record)
        return record

    def append_event_delivery(self, event_id: str, delivery: DeliveryResult) -> None:
        """Append an async delivery outcome record referencing an already-logged transition."""
        rec = {
            "type": "delivery",
            "event_id": event_id,
            "timestamp": datetime.now(tz=timezone.utc).astimezone().isoformat(),
            "delivery": delivery.to_dict(),
        }
        with self._lock:
            self._append_jsonl(self.events_path, rec)

    def log_comparison(
        self,
        reason: str,
        motion_score: float,
        primary_state: str,
        model_results: list[ModelInferenceResult],
        frame_bgr: np.ndarray,
        cfg: DetectorConfig,
        initial_label: ReviewLabel | None = None,
        note: str | None = None,
        save_images: bool = True,
    ) -> dict[str, Any]:
        rec_id = uuid.uuid4().hex[:10]
        annotated_name: str | None = None
        clean_name: str | None = None
        if save_images and not is_aspect_mismatch(frame_bgr, cfg.camera_width, cfg.camera_height):
            annotated_name, clean_name = self.save_snapshot(
                record_id=rec_id,
                frame_bgr=frame_bgr,
                cfg=cfg,
                model_results=model_results,
                prefix=reason,
            )

        per_model = {res.model_name: res.to_summary_dict() for res in model_results}
        desk_hits = [
            res.model_name
            for res in model_results
            if res.max_desk_cat_conf >= cfg.enter_confidence
        ]
        low_hits = [
            res.model_name
            for res in model_results
            if res.max_desk_cat_conf >= 0.15
        ]
        disagreement = 0 < len(desk_hits) < len(model_results)

        record = {
            "id": rec_id,
            "timestamp": datetime.now(tz=timezone.utc).astimezone().isoformat(),
            "reason": reason,
            "motion_score": round(motion_score, 4),
            "primary_state": primary_state,
            "desk_hits": desk_hits,
            "low_conf_hits": low_hits,
            "disagreement": disagreement,
            "models": per_model,
            "snapshot_annotated": annotated_name,
            "snapshot_clean": clean_name,
        }
        with self._lock:
            self._append_jsonl(self.comparisons_path, record)
            self._comparison_ids.add(rec_id)
            self._recent_comparisons.append(record)
            if initial_label is not None:
                self._labels[rec_id] = {
                    "label": initial_label,
                    "note": note or "",
                    "updated_at": datetime.now(tz=timezone.utc).astimezone().isoformat(),
                }
                self._save_labels()
            if annotated_name is not None:
                self._prune_old_snapshots(cfg.max_unlabeled_snapshots, protect_id=rec_id)
        return record

    def set_label(
        self,
        record_id: str,
        label: ReviewLabel,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Set review label for a comparison; preserves existing note when note is None."""
        with self._lock:
            if record_id not in self._comparison_ids:
                raise KeyError(f"Unknown comparison id '{record_id}'")
            existing_note = str(self._labels.get(record_id, {}).get("note", ""))
            entry = {
                "label": label,
                "note": existing_note if note is None else note,
                "updated_at": datetime.now(tz=timezone.utc).astimezone().isoformat(),
            }
            self._labels[record_id] = entry
            self._save_labels()
            return entry

    def _prune_old_snapshots(self, max_unlabeled: int, protect_id: str | None = None) -> None:
        """Bound disk usage in O(N) while prioritizing retention of transitions & disagreements.

        Eviction order for unlabeled snapshots:
          Tier 0 (evict first): routine candidates / heartbeats / motion checks
          Tier 1 (evict second): model disagreements
          Tier 2 (evict last): state transitions (cat_on_desk / cat_off_desk)
        Human-labeled snapshots and the just-saved `protect_id` are never evicted.
        """
        labeled_ids = set(self._labels.keys())
        max_files = max_unlabeled * 2

        evictable: list[tuple[int, float, Path]] = []
        for f in self.snapshots_dir.glob("*.jpg"):
            rec_id = _extract_snapshot_id(f.name)
            if rec_id is not None and (rec_id in labeled_ids or rec_id == protect_id):
                continue
            name_low = f.name.lower()
            if "_cat_on_desk_" in name_low or "_cat_off_desk_" in name_low:
                tier = 2
            elif "_disagreement_" in name_low:
                tier = 1
            else:
                tier = 0
            try:
                mtime = f.stat().st_mtime
            except OSError as exc:
                logger.warning("Failed to stat snapshot %s during prune: %s", f.name, exc)
                continue
            evictable.append((tier, mtime, f))

        excess = len(evictable) - max_files
        if excess <= 0:
            return
        evictable.sort(key=lambda item: (item[0], item[1]))
        for _, _, f in evictable[:excess]:
            try:
                f.unlink()
            except OSError as exc:
                logger.warning("Failed to prune old snapshot %s: %s", f.name, exc)

    def recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._iter_jsonl_safe(self.events_path)
        events_by_id: dict[str, dict[str, Any]] = {}
        ordered_ids: list[str] = []
        deliveries_by_event: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            if row.get("type") == "delivery":
                eid = str(row.get("event_id", ""))
                deliv = row.get("delivery")
                if eid and isinstance(deliv, dict):
                    deliveries_by_event.setdefault(eid, []).append(deliv)
            else:
                eid = str(row.get("id", ""))
                events_by_id[eid] = dict(row)
                ordered_ids.append(eid)
        out: list[dict[str, Any]] = []
        for eid in reversed(ordered_ids[-limit:]):
            ev = events_by_id[eid]
            ev["deliveries"] = list(ev.get("deliveries") or []) + deliveries_by_event.get(eid, [])
            out.append(ev)
        return out

    def recent_comparisons(self, limit: int = 60) -> list[dict[str, Any]]:
        """Return recent comparisons in O(limit) from the bounded in-memory ring buffer."""
        with self._lock:
            items = list(self._recent_comparisons)[-limit:]
            labels_copy = dict(self._labels)
        out = []
        for rec in reversed(items):
            copy_rec = dict(rec)
            copy_rec["review"] = labels_copy.get(copy_rec.get("id", ""))
            out.append(copy_rec)
        return out

    def compute_model_summary(self, enter_threshold: float = 0.40) -> dict[str, Any]:
        """Aggregate per-model stats from comparisons.jsonl + review labels (with mtime cache)."""
        if not self.comparisons_path.exists():
            return {"total_comparisons": 0, "disagreements": 0, "labeled_count": 0, "models": {}}

        stat = self.comparisons_path.stat()
        with self._lock:
            cache_key = (stat.st_mtime_ns, stat.st_size, self._labels_version, round(enter_threshold, 4))
            if self._summary_cache_key == cache_key and self._summary_cache_val is not None:
                return self._summary_cache_val
            labels_copy = dict(self._labels)

        rows = self._iter_jsonl_safe(self.comparisons_path)
        stats: dict[str, dict[str, Any]] = {}
        total = 0
        labeled_count = 0
        disagreements = 0

        for rec in rows:
            total += 1
            if rec.get("disagreement"):
                disagreements += 1
            review = labels_copy.get(rec.get("id", ""))
            review_label = review["label"] if review else None
            if review_label:
                labeled_count += 1

            for mname, mdata in rec.get("models", {}).items():
                st = stats.setdefault(
                    mname,
                    {
                        "frames": 0,
                        "desk_hits_at_threshold": 0,
                        "desk_hits_low_conf": 0,
                        "latency_sum_ms": 0.0,
                        "tp": 0,
                        "fp": 0,
                        "fn": 0,
                        "tn": 0,
                    },
                )
                st["frames"] += 1
                st["latency_sum_ms"] += float(mdata.get("latency_ms", 0.0))
                conf = float(mdata.get("max_desk_cat_conf", 0.0))
                predicted_cat = conf >= enter_threshold
                if predicted_cat:
                    st["desk_hits_at_threshold"] += 1
                if conf >= 0.15:
                    st["desk_hits_low_conf"] += 1

                if review_label in ("true_positive", "missed_cat"):
                    if predicted_cat:
                        st["tp"] += 1
                    else:
                        st["fn"] += 1
                elif review_label == "false_positive":
                    if predicted_cat:
                        st["fp"] += 1
                    else:
                        st["tn"] += 1

        summary_models: dict[str, Any] = {}
        for mname, st in stats.items():
            frames = max(1, st["frames"])
            tp, fp, fn = st["tp"], st["fp"], st["fn"]
            precision = round(tp / (tp + fp), 3) if (tp + fp) > 0 else None
            recall = round(tp / (tp + fn), 3) if (tp + fn) > 0 else None
            summary_models[mname] = {
                "frames": st["frames"],
                "avg_latency_ms": round(st["latency_sum_ms"] / frames, 2),
                "desk_hits_at_threshold": st["desk_hits_at_threshold"],
                "desk_hits_low_conf": st["desk_hits_low_conf"],
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": st["tn"],
                "precision": precision,
                "recall": recall,
            }

        result = {
            "total_comparisons": total,
            "disagreements": disagreements,
            "labeled_count": labeled_count,
            "models": summary_models,
        }
        with self._lock:
            self._summary_cache_key = cache_key
            self._summary_cache_val = result
        return result
