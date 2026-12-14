from __future__ import annotations

import threading
import time
import base64
import json
import logging
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import Settings
from .database import DetectionStore
from .evidence import EvidenceService
from .tracking import TrackState, make_byte_tracker, update_tracks
from .verification import PhoneVerifier


PHONE_NAMES = {"cell phone", "mobile phone", "phone", "smartphone", "cellphone"}
logger = logging.getLogger(__name__)


def suppress_duplicate_phone_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.50) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the highest-scoring box for each overlapping phone candidate."""
    if len(boxes) < 2:
        indices = np.arange(len(boxes), dtype=int)
        return boxes, scores, indices
    order = np.argsort(scores)[::-1]
    kept: list[int] = []
    for index in order:
        candidate = boxes[index]
        if kept:
            overlaps = []
            for prior_index in kept:
                prior = boxes[prior_index]
                left = max(float(candidate[0]), float(prior[0]))
                top = max(float(candidate[1]), float(prior[1]))
                right = min(float(candidate[2]), float(prior[2]))
                bottom = min(float(candidate[3]), float(prior[3]))
                intersection = max(0.0, right-left) * max(0.0, bottom-top)
                area_candidate = max(0.0, float(candidate[2]-candidate[0])) * max(0.0, float(candidate[3]-candidate[1]))
                area_prior = max(0.0, float(prior[2]-prior[0])) * max(0.0, float(prior[3]-prior[1]))
                union = area_candidate + area_prior - intersection
                overlap_min = intersection / max(1e-9, min(area_candidate, area_prior))
                overlaps.append(intersection / max(1e-9, union) >= iou_threshold or overlap_min >= 0.90)
            if any(overlaps):
                continue
        kept.append(int(index))
    indices = np.asarray(kept, dtype=int)
    return boxes[indices], scores[indices], indices


@dataclass
class CameraState:
    tracker: Any | None = None
    tracker_confidence: float | None = None
    camera_name: str = ""
    tracks: dict[int, TrackState] = field(default_factory=dict)
    last_frame_at: float = 0.0
    last_processing_fps: float = 0.0
    processing_times: deque[float] = field(default_factory=lambda: deque(maxlen=30))
    frames: int = 0
    visible_detections: int = 0
    visible_people_count: int = 0
    last_error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class DetectionService:
    def __init__(self, config: Settings, store: DetectionStore, evidence: EvidenceService):
        self.config = config
        self.store = store
        self.evidence = evidence
        self.model: Any | None = None
        self.torch: Any | None = None
        self.yolo_class: Any | None = None
        self.model_error: str | None = "Model has not been loaded yet."
        self.model_loading = False
        self.phone_class_id: int | None = None
        self.person_class_id: int | None = None
        self.device: str | None = None
        self.half = False
        self.model_lock = threading.Lock()
        self.cameras: dict[str, CameraState] = {}
        self.cameras_lock = threading.Lock()
        self.last_model_device: dict[str, Any] = {}
        self.verifier: PhoneVerifier | None = None

    @property
    def ready(self) -> bool:
        return self.model is not None and self.phone_class_id is not None and not self.model_loading and self.model_error is None

    def load_model(self) -> None:
        self.model_loading = True
        self.model_error = "Loading YOLO weights and initializing the inference runtime."
        try:
            import torch
            from ultralytics import YOLO
            self.torch = torch
            self.yolo_class = YOLO
            requested = self.config.device.lower()
            if requested == "auto":
                self.device = "0" if self._cuda_probe() else "cpu"
            elif requested in {"cuda", "0", "cuda:0"}:
                if not self._cuda_probe():
                    raise RuntimeError("CUDA was requested but PyTorch could not run a CUDA operation. Use CLASSWATCH_DEVICE=auto or cpu.")
                self.device = "0"
            else:
                self.device = "cpu"
            model_arg: str | Path = self.config.model
            candidate = Path(self.config.model)
            if candidate.suffix == ".pt":
                if candidate.is_absolute() or candidate.parent != Path("."):
                    if not candidate.is_absolute():
                        candidate = self.config.root / candidate
                    if not candidate.exists():
                        raise FileNotFoundError(f"Configured model weights not found: {candidate}")
                    model_arg = candidate
                else:
                    local_weights = self.config.root / "backend" / "models" / candidate.name
                    if local_weights.exists():
                        model_arg = local_weights
            # Named Ultralytics weights (yolo26n.pt) download through Ultralytics on first startup.
            self.model = self.yolo_class(str(model_arg))
            names = self.model.names
            pairs = names.items() if isinstance(names, dict) else enumerate(names)
            for class_id, name in pairs:
                normalized_name = str(name).strip().lower()
                if normalized_name == "person":
                    self.person_class_id = int(class_id)
                if normalized_name in PHONE_NAMES:
                    self.phone_class_id = int(class_id)
            if self.phone_class_id is None:
                raise ValueError(f"Model '{self.config.model}' has no COCO cell phone class (or supported phone class name).")
            self.half = self.device != "cpu" and self.torch.cuda.get_device_capability(0)[0] >= 5
            self._warmup_and_verify()
            if self.config.verifier_enabled:
                verifier_device = "cuda:0" if self.device != "cpu" else "cpu"
                self.verifier = PhoneVerifier(verifier_device, self.config.verifier_threshold, self.config.verifier_margin, self.config.verifier_model)
                self.verifier.load()
                if not self.verifier.ready:
                    logger.error("Phone verifier is unavailable; confirmed detections will fail closed. model=%s device=%s error=%s",
                        self.config.verifier_model, verifier_device, self.verifier.error)
                else:
                    logger.info("Phone verifier ready: model=%s device=%s", self.config.verifier_model, verifier_device)
            self.model_error = None
        except Exception as exc:  # Keep API up so health reports the model error instead of a generic crash.
            self.model = None
            self.phone_class_id = None
            self.model_error = f"{type(exc).__name__}: {exc}"
            logger.exception("YOLO detector initialization failed (model=%s, requested_device=%s)", self.config.model, self.config.device)
        finally:
            self.model_loading = False

    def _cuda_probe(self) -> bool:
        import torch
        self.torch = torch
        if not torch.cuda.is_available():
            return False
        # Test an actual CUDA kernel, not just driver/GPU enumeration.
        probe = torch.ones((32, 32), device="cuda:0") @ torch.ones((32, 32), device="cuda:0")
        torch.cuda.synchronize(0)
        return bool(probe[0, 0].item() == 32)

    def _warmup_and_verify(self) -> None:
        assert self.model is not None
        sample = np.zeros((self.config.imgsz, self.config.imgsz, 3), dtype=np.uint8)
        warmup = {"imgsz": self.config.imgsz, "device": self.device, "quantize": 16 if self.half else 32,
            "classes": [value for value in (self.phone_class_id, self.person_class_id) if value is not None], "conf": self.config.confidence, "iou": self.config.iou,
            "max_det": self.config.max_detections, "verbose": False}
        if self.config.tile:
            warmup.update({"tile": self.config.tile, "batch": 1})
        self.model.predict(sample, **warmup)
        if self.device != "cpu":
            self.torch.cuda.synchronize(0)
            if not self.torch.cuda.is_initialized():
                raise RuntimeError("CUDA operation did not initialize successfully.")

    def _camera(self, camera_id: str, confidence: float) -> CameraState:
        with self.cameras_lock:
            if camera_id not in self.cameras:
                self.cameras[camera_id] = CameraState()
            state = self.cameras[camera_id]
            if state.tracker is None or state.tracker_confidence != confidence:
                state.tracker = make_byte_tracker(self.config.track_buffer, confidence)
                state.tracker_confidence = confidence
                state.tracks.clear()
            return state

    def process(self, camera_id: str, frame: np.ndarray, camera_fps: float | None = None, *, camera_name: str = "", confidence: float | None = None, imgsz: int | None = None, tile: int | None = None, tile_batch: int | None = None, confirm_frames: int | None = None, cooldown_seconds: int | None = None, track: bool = True, verification_threshold: float | None = None, verification_margin: float | None = None) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeError(self.model_error or "Detection model is not available.")
        threshold = confidence if confidence is not None else self.config.confidence
        state = self._camera(camera_id, threshold)
        if camera_name:
            state.camera_name = camera_name[:128]
        if not self.model_lock.acquire(blocking=False):
            raise RuntimeError("inference_busy")
        start = time.perf_counter()
        try:
            assert self.model is not None and self.phone_class_id is not None
            image_size = imgsz or self.config.imgsz
            tile_size = tile or 0
            classes = [self.phone_class_id]
            if tile_size:
                result = self.model.predict(frame, imgsz=image_size, tile=tile_size, batch=tile_batch or self.config.tile_batch,
                    device=self.device, quantize=16 if self.half else 32, classes=classes, conf=threshold, iou=self.config.iou,
                    max_det=self.config.max_detections, verbose=False)[0]
                person_result = None
                if self.person_class_id is not None:
                    person_result = self.model.predict(frame, imgsz=image_size, device=self.device, quantize=16 if self.half else 32,
                        classes=[self.person_class_id], conf=self.config.person_confidence, iou=self.config.iou,
                        max_det=self.config.max_detections, verbose=False)[0]
            else:
                infer_confidence = min(threshold, self.config.person_confidence) if self.person_class_id is not None else threshold
                result = self.model.predict(frame, imgsz=image_size, device=self.device, quantize=16 if self.half else 32,
                    classes=[value for value in (self.phone_class_id, self.person_class_id) if value is not None],
                    conf=infer_confidence, iou=self.config.iou, max_det=self.config.max_detections, verbose=False)[0]
                person_result = result
            all_classes = result.boxes.cls.cpu().numpy().astype(int)
            all_boxes = result.boxes.xyxy.cpu().numpy()
            all_scores = result.boxes.conf.cpu().numpy()
            phone_positions = np.flatnonzero((all_classes == self.phone_class_id) & (all_scores >= threshold))
            if tile_size:
                person_boxes = person_result.boxes.xyxy.cpu().numpy() if person_result is not None else np.empty((0, 4), dtype=np.float32)
                person_scores = person_result.boxes.conf.cpu().numpy() if person_result is not None else np.empty((0,), dtype=np.float32)
            elif self.person_class_id is not None:
                person_classes = person_result.boxes.cls.cpu().numpy().astype(int)
                person_all_boxes = person_result.boxes.xyxy.cpu().numpy()
                person_all_scores = person_result.boxes.conf.cpu().numpy()
                person_positions = np.flatnonzero((person_classes == self.person_class_id) & (person_all_scores >= self.config.person_confidence))
                person_boxes = person_all_boxes[person_positions]
                person_scores = person_all_scores[person_positions]
            else:
                person_boxes = np.empty((0, 4), dtype=np.float32)
                person_scores = np.empty((0,), dtype=np.float32)
            raw_candidate_count = len(phone_positions)
            candidate_boxes = all_boxes[phone_positions]
            candidate_scores = all_scores[phone_positions]
            deduplicated_boxes, deduplicated_scores, kept_positions = suppress_duplicate_phone_boxes(candidate_boxes, candidate_scores)
            phone_positions = phone_positions[kept_positions]
            raw_boxes = deduplicated_boxes
            raw_scores = deduplicated_scores
            raw_count = len(raw_boxes)
            verified_indices: list[int] = []
            verification_rows: list[dict[str, Any]] = []
            if self.verifier and self.verifier.ready and raw_count:
                if verification_threshold is not None:
                    self.verifier.threshold = verification_threshold
                if verification_margin is not None:
                    self.verifier.min_margin = verification_margin
                verifications = self.verifier.classify_many(frame, [tuple(float(v) for v in box) for box in raw_boxes])
                verified_indices = [index for index, item in enumerate(verifications) if item.accepted]
                verification_rows = [{"box": tuple(float(v) for v in raw_boxes[index]), "detector_confidence": float(raw_scores[index]),
                    "verification_label": item.label, "verification_score": item.score, "verification_margin": item.margin,
                    "verification_status": "verified_phone" if item.accepted else "unverified", "verification_reason": item.reason}
                    for index, item in enumerate(verifications)]
            verified_boxes = None
            if self.verifier and self.verifier.ready:
                from ultralytics.engine.results import Boxes
                data = result.boxes.data[phone_positions][verified_indices]
                verified_boxes = Boxes(data, result.orig_shape)
            else:
                verified_indices = []
                verification_rows = [{"box": tuple(float(v) for v in raw_boxes[index]), "detector_confidence": float(raw_scores[index]),
                    "verification_label": "unknown object", "verification_score": None, "verification_margin": None,
                    "verification_status": "unverified", "verification_reason": "verifier_unavailable"} for index in range(raw_count)]
                from ultralytics.engine.results import Boxes
                verified_boxes = Boxes(result.boxes.data[:0], result.orig_shape)
            now = time.monotonic()
            events: list[dict[str, Any]] = []
            if track:
                with state.lock:
                    assert state.tracker is not None
                    confirmed, events = update_tracks(state.tracker, state.tracks, result, now, confirm_frames or self.config.confirm_frames, cooldown_seconds if cooldown_seconds is not None else self.config.event_cooldown_seconds, self.config.current_ttl_seconds, verified_boxes, [verification_rows[i] for i in verified_indices] if self.verifier and self.verifier.ready else None)
            else:
                confirmed = [{"box": tuple(float(v) for v in raw_boxes[index]), "confidence": float(raw_scores[index]), "track_id": None, "confirmed": True,
                    "verification_score": verification_rows[index].get("verification_score") if index < len(verification_rows) else None,
                    "verification_label": verification_rows[index].get("verification_label", "mobile phone") if index < len(verification_rows) else "mobile phone",
                    "verification_margin": verification_rows[index].get("verification_margin") if index < len(verification_rows) else None} for index in verified_indices]
            elapsed = time.perf_counter() - start
            height, width = frame.shape[:2]
            with state.lock:
                state.frames += 1
                state.last_frame_at = now
                state.last_processing_fps = 1 / elapsed if elapsed > 0 else 0
                state.processing_times.append(elapsed)
                state.visible_detections = len(confirmed)
                state.visible_people_count = len(person_boxes)
                state.last_error = None
            persisted_events = 0
            for event in events:
                event_id = self.store.add_event(camera_id, camera_name or state.camera_name or camera_id,
                    int(event["track_id"]), float(event["confidence"]), event["box"], (width, height),
                    cooldown_seconds=self.config.event_cooldown_seconds)
                if event_id is not None:
                    persisted_events += 1
                    saved_name = self.evidence.save_phone_crop(frame, event["box"])
                    if saved_name:
                        self.store.set_evidence_path(event_id, saved_name)
            output = []
            for item in confirmed:
                x1, y1, x2, y2 = item["box"]
                output.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "x1_norm": x1 / width, "y1_norm": y1 / height, "x2_norm": x2 / width, "y2_norm": y2 / height,
                    "confidence": item["confidence"], "confidence_percent": round(item["confidence"] * 100, 1),
                    "class_name": "cell phone", "track_id": item["track_id"], "confirmed": True,
                    "verification_score": item.get("verification_score"), "verification_label": item.get("verification_label", "mobile phone"),
                    "verification_margin": item.get("verification_margin")})
            gpu_used = None
            if self.device != "cpu" and self.torch and self.torch.cuda.is_available():
                gpu_used = round(self.torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
            return {"camera_id": camera_id, "model": self.config.model, "device": f"cuda:{self.device}" if self.device != "cpu" else "cpu",
                "model_ready": True, "frame_width": width, "frame_height": height, "camera_fps": camera_fps,
                "processing_fps": round(1 / elapsed, 2) if elapsed else None, "processing_ms": round(elapsed * 1000, 2),
                "current_detection_count": len(output), "candidate_detection_count": raw_count, "raw_candidate_detection_count": raw_candidate_count, "unverified_detection_count": raw_count - len(verified_indices),
                "verification_model": self.config.verifier_model if self.verifier and self.verifier.ready else None,
                "verification_status": "ready" if self.verifier and self.verifier.ready else "unavailable" if self.config.verifier_enabled else "disabled",
                "candidate_verification": verification_rows, "detections": output,
                "visible_people_count": int(len(person_boxes)),
                "person_detection_status": "available" if self.person_class_id is not None else "unavailable_model_class_missing",
                "person_confidence_threshold": self.config.person_confidence,
                "mean_person_confidence": float(np.mean(person_scores)) if len(person_scores) else None,
                "person_detections": [{"x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]), "y2": float(box[3]), "confidence": float(score)} for box, score in zip(person_boxes, person_scores)],
                "events_created": persisted_events, "gpu_memory_used_mb": gpu_used, "error": None}
        finally:
            self.model_lock.release()

    def diagnose(self, frame: np.ndarray, thresholds: list[float], imgsz: int = 640, tile: int = 0, save_debug: bool = True, verification_threshold: float | None = None, verification_margin: float | None = None) -> dict[str, Any]:
        """Run an unfiltered, no-tracking diagnostic and retain private test artifacts."""
        if not self.ready:
            raise RuntimeError(self.model_error or "Detection model is not available.")
        if not self.model_lock.acquire(blocking=False):
            raise RuntimeError("inference_busy")
        try:
            assert self.model is not None and self.phone_class_id is not None
            height, width = frame.shape[:2]
            # Capture candidates for all COCO classes at a very low score. The app's
            # phone class and requested thresholds are applied only after prediction.
            if self.device != "cpu":
                self.torch.cuda.synchronize(0)
            start = time.perf_counter()
            kwargs = {"imgsz": imgsz, "conf": 0.001, "iou": self.config.iou,
                "max_det": max(300, self.config.max_detections), "device": self.device,
                "quantize": 16 if self.half else 32, "verbose": False, "batch": 1}
            if tile:
                kwargs["tile"] = tile
            result = self.model.predict(frame, **kwargs)[0]
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            if self.device != "cpu":
                self.torch.cuda.synchronize(0)
            elapsed_ms = (time.perf_counter() - start) * 1000
            names = self.model.names
            name_for = lambda class_id: str(names.get(class_id, class_id) if isinstance(names, dict) else names[class_id])
            predictions = [{"class_id": int(class_id), "class_name": name_for(int(class_id)),
                "confidence": float(score), "confidence_percent": round(float(score) * 100, 2),
                "x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]), "y2": float(box[3])}
                for box, score, class_id in zip(boxes, scores, classes)]
            phone_predictions = [p for p in predictions if p["class_id"] == self.phone_class_id]
            threshold_counts = [{"threshold": value, "count": sum(p["confidence"] >= value for p in phone_predictions)} for value in thresholds]
            phone_boxes = [(p["x1"], p["y1"], p["x2"], p["y2"]) for p in phone_predictions]
            verification_start = time.perf_counter()
            if self.verifier and self.verifier.ready:
                if verification_threshold is not None:
                    self.verifier.threshold = verification_threshold
                if verification_margin is not None:
                    self.verifier.min_margin = verification_margin
            verification_results = self.verifier.classify_many(frame, phone_boxes) if self.verifier and self.verifier.ready else []
            verification_ms = (time.perf_counter() - verification_start) * 1000
            verifier_rows = [{"detector_confidence": pred["confidence"], "verification_label": item.label, "verification_score": item.score,
                "verification_margin": item.margin, "verification_status": "verified_phone" if item.accepted else "unverified", "verification_reason": item.reason,
                "x1": pred["x1"], "y1": pred["y1"], "x2": pred["x2"], "y2": pred["y2"]}
                for pred, item in zip(phone_predictions, verification_results)]
            if phone_predictions and not verifier_rows:
                verifier_rows = [{"detector_confidence": pred["confidence"], "verification_label": "unknown object", "verification_score": None,
                    "verification_margin": None, "verification_status": "unverified", "verification_reason": "verifier_unavailable",
                    "x1": pred["x1"], "y1": pred["y1"], "x2": pred["x2"], "y2": pred["y2"]} for pred in phone_predictions]
            annotated = frame.copy()
            for pred in predictions:
                if pred["class_id"] != self.phone_class_id:
                    continue
                x1, y1, x2, y2 = (int(round(pred[key])) for key in ("x1", "y1", "x2", "y2"))
                phone_index = next((i for i, phone in enumerate(phone_predictions) if phone is pred), -1)
                verified = phone_index >= 0 and phone_index < len(verification_results) and verification_results[phone_index].accepted
                color = (70, 226, 173) if verified else (45, 70, 230)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, max(2, round(max(width, height) / 1200)))
                verifier_text = f" · {verification_results[phone_index].label}" if phone_index >= 0 and phone_index < len(verification_results) else " · verifier unavailable"
                label = f"{pred['class_name']} {pred['confidence']:.3f}{verifier_text}"
                cv2.putText(annotated, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.5, max(width, height) / 2500), color, 2, cv2.LINE_AA)
            def jpeg_data(image: np.ndarray) -> str:
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    raise RuntimeError("OpenCV could not encode diagnostic image.")
                return base64.b64encode(encoded).decode("ascii")
            artifact_id = None
            if save_debug:
                output_dir = self.config.root / "backend" / "storage" / "debug-tests"
                output_dir.mkdir(parents=True, exist_ok=True)
                artifact_id = uuid.uuid4().hex
                original_path = output_dir / f"{artifact_id}-original.jpg"
                annotated_path = output_dir / f"{artifact_id}-predictions.jpg"
                result_path = output_dir / f"{artifact_id}-predictions.json"
                if not cv2.imwrite(str(original_path), frame) or not cv2.imwrite(str(annotated_path), annotated):
                    raise RuntimeError("Could not save private diagnostic images.")
                crop_dir = output_dir / f"{artifact_id}-crops"
                if verifier_rows:
                    crop_dir.mkdir(parents=True, exist_ok=True)
                    for index, row in enumerate(verifier_rows):
                        x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
                        pad_x, pad_y = (x2-x1)*0.5, (y2-y1)*0.5
                        crop = frame[max(0, int(y1-pad_y)):min(height, int(y2+pad_y)), max(0, int(x1-pad_x)):min(width, int(x2+pad_x))]
                        if crop.size:
                            cv2.imwrite(str(crop_dir / f"candidate-{index:03d}-{row['verification_status']}.jpg"), crop)
                result_path.write_text(json.dumps({"artifact_id": artifact_id, "model": self.config.model,
                    "device": self.device, "phone_class_id": self.phone_class_id, "imgsz": imgsz,
                    "tile": tile or None, "frame_width": width, "frame_height": height,
                    "inference_ms": round(elapsed_ms, 2), "predictions": predictions,
                    "verification_ms": round(verification_ms, 2), "total_pipeline_ms": round(elapsed_ms + verification_ms, 2),
                    "phone_threshold_counts": threshold_counts, "verifier_model": self.config.verifier_model if self.verifier and self.verifier.ready else None,
                    "verifier_threshold": self.verifier.threshold if self.verifier and self.verifier.ready else self.config.verifier_threshold,
                    "verifier_margin": self.verifier.min_margin if self.verifier and self.verifier.ready else self.config.verifier_margin,
                    "verification": verifier_rows}, indent=2), encoding="utf-8")
            return {"artifact_id": artifact_id, "model": self.config.model, "device": f"cuda:{self.device}" if self.device != "cpu" else "cpu",
                "fp16": self.half, "phone_class_id": self.phone_class_id, "frame_width": width, "frame_height": height,
                "input_pixel_format": "OpenCV BGR; Ultralytics performs its standard preprocessing and RGB conversion",
                "imgsz": imgsz, "tile": tile or None, "candidate_count_all_classes": len(predictions),
                "candidate_count_phone": len(phone_predictions), "inference_ms": round(elapsed_ms, 2),
                "verification_ms": round(verification_ms, 2), "total_pipeline_ms": round(elapsed_ms + verification_ms, 2),
                "gpu_memory_allocated_mb": round(self.torch.cuda.memory_allocated(0) / 1048576, 1) if self.device != "cpu" else None,
                "threshold_counts": threshold_counts, "predictions": predictions, "verification_model": self.config.verifier_model if self.verifier and self.verifier.ready else None,
                "verification_ready": bool(self.verifier and self.verifier.ready),
                "verification_threshold": self.verifier.threshold if self.verifier and self.verifier.ready else self.config.verifier_threshold,
                "verification_margin_required": self.verifier.min_margin if self.verifier and self.verifier.ready else self.config.verifier_margin, "verification": verifier_rows,
                "original_jpeg_base64": jpeg_data(frame), "annotated_jpeg_base64": jpeg_data(annotated)}
        finally:
            self.model_lock.release()

    def camera_status(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self.cameras_lock:
            stale_ids = []
            for camera_id, state in self.cameras.items():
                with state.lock:
                    if state.last_frame_at and now - state.last_frame_at > 60:
                        stale_ids.append(camera_id)
            for camera_id in stale_ids:
                self.cameras.pop(camera_id, None)
            states = list(self.cameras.items())
        output = []
        for camera_id, state in states:
            with state.lock:
                age = now - state.last_frame_at if state.last_frame_at else None
                recent = age is not None and age <= self.config.current_ttl_seconds * 2
                output.append({"camera_id": camera_id, "camera_name": state.camera_name or camera_id, "status": "active" if age is not None and age <= 3 else "idle", "processing_fps": round(state.last_processing_fps, 2), "visible_detections": state.visible_detections if recent else 0, "visible_people_count": state.visible_people_count if recent else 0, "frames_processed": state.frames, "last_frame_seconds_ago": round(age, 2) if age is not None else None})
        return output

    def visible_count(self) -> int:
        return sum(camera["visible_detections"] for camera in self.camera_status())

    def gpu_status(self) -> dict[str, Any]:
        if self.device == "cpu" or not self.torch or not self.torch.cuda.is_available():
            return {"available": False, "device_name": None, "total_mb": None, "free_mb": None, "allocated_mb": None, "fp16": False}
        free, total = self.torch.cuda.mem_get_info(0)
        return {"available": True, "device_name": self.torch.cuda.get_device_name(0), "total_mb": round(total / 1048576, 1), "free_mb": round(free / 1048576, 1), "allocated_mb": round(self.torch.cuda.memory_allocated(0) / 1048576, 1), "fp16": self.half}
