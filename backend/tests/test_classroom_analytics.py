from pathlib import Path

import pytest

from backend.app.database import DetectionStore
from backend.app.detection import suppress_duplicate_phone_boxes


def test_classroom_session_lifecycle_and_private_aggregate_samples(tmp_path: Path):
    store = DetectionStore(tmp_path / "classroom.sqlite3")
    session = store.start_session("web-test", "Test webcam")
    assert session["status"] == "active"
    assert store.active_session("web-test")["session_id"] == session["session_id"]

    assert store.record_observation(session["session_id"], 3, 0.82, 1, 1280, 720)
    # Sampling is intentionally rate-limited to avoid writing every processed frame.
    assert not store.record_observation(session["session_id"], 4, 0.77, 0, 1280, 720)
    report = store.get_session_report(session["session_id"])
    assert report["sample_count"] == 1
    assert report["people_detected_peak"] == 3
    assert report["activity_signals"]["writing"]["status"] == "unavailable"
    assert report["data_quality"]["video_stored"] is False

    assert store.update_session_status(session["session_id"], "pause")["status"] == "paused"
    assert store.active_session("web-test") is None
    assert store.update_session_status(session["session_id"], "resume")["status"] == "active"
    assert store.update_session_status(session["session_id"], "end")["status"] == "ended"
    assert store.update_session_status(session["session_id"], "resume") is None
    assert store.delete_session(session["session_id"])
    assert store.get_session_report(session["session_id"]) is None


def test_one_active_or_paused_session_per_camera(tmp_path: Path):
    store = DetectionStore(tmp_path / "classroom.sqlite3")
    first = store.start_session("cam-1", "Room camera")
    with pytest.raises(ValueError):
        store.start_session("cam-1", "Duplicate session")
    store.update_session_status(first["session_id"], "pause")
    with pytest.raises(ValueError):
        store.start_session("cam-1", "Paused session conflict")
    store.update_session_status(first["session_id"], "end")
    assert store.start_session("cam-1", "Next session")["status"] == "active"


def test_phone_box_suppression_removes_overlapping_duplicate_only():
    import numpy as np

    boxes = np.asarray([[10, 10, 80, 100], [12, 12, 82, 102], [150, 20, 220, 110]], dtype=np.float32)
    scores = np.asarray([0.91, 0.63, 0.77], dtype=np.float32)
    kept_boxes, kept_scores, kept_indices = suppress_duplicate_phone_boxes(boxes, scores)
    assert len(kept_boxes) == len(kept_scores) == 2
    assert set(kept_indices.tolist()) == {0, 2}


def test_detection_events_at_same_camera_location_are_debounced(tmp_path: Path):
    store = DetectionStore(tmp_path / "detections.sqlite3")
    first = store.add_event("cam-a", "Camera A", 1, 0.9, (10, 10, 60, 100), (640, 480), cooldown_seconds=60)
    duplicate = store.add_event("cam-a", "Camera A", 2, 0.8, (12, 12, 61, 101), (640, 480), cooldown_seconds=60)
    distinct = store.add_event("cam-a", "Camera A", 3, 0.8, (200, 20, 250, 100), (640, 480), cooldown_seconds=60)
    assert first is not None and duplicate is None and distinct is not None
    assert store.events_count() == 2


