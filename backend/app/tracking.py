from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np



@dataclass
class TrackState:
    hits: int = 0
    last_seen: float = 0.0
    last_event_at: float = 0.0
    confidence: float = 0.0
    box: tuple[float, float, float, float] = (0, 0, 0, 0)


def make_byte_tracker(track_buffer: int, confidence: float = 0.25) -> Any:
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml
    cfg = YAML.load(check_yaml("bytetrack.yaml"))
    cfg["track_buffer"] = track_buffer
    # ByteTrack's defaults are often higher than a deliberately sensitive YOLO
    # threshold. Keep them tied to the detector so valid low-score candidates can
    # start and persist as tracks long enough for frame verification.
    cfg["track_high_thresh"] = max(0.001, confidence * 0.95)
    cfg["track_low_thresh"] = max(0.001, min(0.05, confidence * 0.5))
    cfg["new_track_thresh"] = max(0.001, confidence * 0.95)
    # Confidence is already applied by YOLO. Fusing it again into IoU association
    # makes identical low-score phone boxes (e.g. 0.03) fail the match threshold.
    cfg["fuse_score"] = False
    return BYTETracker(IterableSimpleNamespace(**cfg))


def update_tracks(tracker: Any, track_states: dict[int, TrackState], result: Any, now: float, confirm_frames: int, cooldown: float, current_ttl: float, boxes_override: Any | None = None, verification: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run a camera-local ByteTrack instance and confirm phone tracks over frames."""
    boxes = (boxes_override if boxes_override is not None else result.boxes).cpu().numpy()
    tracked = tracker.update(boxes, result.orig_img)
    seen: set[int] = set()
    detections: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    width, height = result.orig_shape[1], result.orig_shape[0]
    for row in tracked:
        x1, y1, x2, y2, raw_track_id, confidence, _, detection_index = row[:8]
        track_id = int(raw_track_id)
        height, width = result.orig_shape[0], result.orig_shape[1]
        x1, y1 = max(0.0, float(x1)), max(0.0, float(y1))
        x2, y2 = min(float(width), max(x1 + 1.0, float(x2))), min(float(height), max(y1 + 1.0, float(y2)))
        seen.add(track_id)
        state = track_states.setdefault(track_id, TrackState())
        state.hits = state.hits + 1 if now - state.last_seen <= current_ttl * 2 else 1
        state.last_seen = now
        state.confidence = float(confidence)
        state.box = (x1, y1, x2, y2)
        metadata = verification[int(detection_index)] if verification and int(detection_index) < len(verification) else {}
        item = {"box": state.box, "confidence": state.confidence, "track_id": track_id, "confirmed": state.hits >= confirm_frames,
            "verification_score": metadata.get("verification_score"), "verification_label": metadata.get("verification_label", "mobile phone"),
            "verification_margin": metadata.get("verification_margin")}
        if item["confirmed"]:
            detections.append(item)
            if now - state.last_event_at >= cooldown:
                events.append(item)
                state.last_event_at = now
    for track_id, state in list(track_states.items()):
        if now - state.last_seen > max(current_ttl * 6, 10.0):
            track_states.pop(track_id, None)
    return detections, events
