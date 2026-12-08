from __future__ import annotations

from types import SimpleNamespace

from backend.app.tracking import TrackState, update_tracks


class FakeBoxes:
    def __init__(self, rows):
        self.rows = rows
    def cpu(self): return self
    def numpy(self): return self.rows


class FakeTracker:
    def __init__(self): self.calls = 0
    def update(self, boxes, image):
        self.calls += 1
        return [[10, 20, 60, 90, 7, .83, 67, 0]]


def test_confirmation_waits_for_multiple_frames_and_events_are_debounced():
    tracker = FakeTracker(); states: dict[int, TrackState] = {}
    result = SimpleNamespace(boxes=FakeBoxes([[10,20,60,90, .83, 67]]), orig_img=None, orig_shape=(200,300))
    first, events_first = update_tracks(tracker, states, result, 100.0, 2, 60.0, 1.5)
    second, events_second = update_tracks(tracker, states, result, 100.3, 2, 60.0, 1.5)
    third, events_third = update_tracks(tracker, states, result, 100.6, 2, 60.0, 1.5)
    assert first == [] and events_first == []
    assert second[0]["confirmed"] and len(events_second) == 1
    assert len(third) == 1 and events_third == []


def test_tracks_are_isolated_per_camera_by_service_registry():
    from backend.app.detection import CameraState
    first = CameraState(tracker=object()); second = CameraState(tracker=object())
    assert first is not second
    assert first.tracks is not second.tracks


def test_byte_tracker_thresholds_follow_configured_detector_confidence():
    from backend.app.tracking import make_byte_tracker
    tracker = make_byte_tracker(30, 0.03)
    assert tracker.args.new_track_thresh < 0.03
    assert tracker.args.track_high_thresh < 0.03
    assert tracker.args.track_low_thresh < tracker.args.track_high_thresh
    assert tracker.args.fuse_score is False


def test_byte_tracker_keeps_repeated_low_confidence_phone_box():
    import numpy as np
    from ultralytics.engine.results import Boxes
    from backend.app.tracking import make_byte_tracker
    tracker = make_byte_tracker(30, 0.02)
    detections = Boxes(np.array([[40, 50, 80, 100, 0.03, 67]], dtype=np.float32), (200, 300)).numpy()
    first = tracker.update(detections)
    second = tracker.update(detections)
    third = tracker.update(detections)
    assert len(first) == len(second) == len(third) == 1
    assert first[0][4] == second[0][4] == third[0][4]
