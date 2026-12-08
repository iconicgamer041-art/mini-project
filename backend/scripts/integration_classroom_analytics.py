from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.app.config import settings

BASE = "http://127.0.0.1:8000/api/v1"


def call(path: str, method: str = "GET", data: dict | None = None, headers: dict | None = None):
    body = json.dumps(data).encode() if data is not None else None
    request = urllib.request.Request(BASE + path, data=body, method=method,
        headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def main() -> None:
    for _ in range(60):
        _, health = call("/health")
        if health.get("model_ready") and health.get("verification", {}).get("ready"):
            break
        time.sleep(1)
    assert health.get("model_ready"), health
    print(f"health: {health['status']} {health['device']}; verifier ready")

    camera_id = "analytics-test-" + uuid.uuid4().hex[:10]
    code, started = call("/classroom/sessions", "POST", {"camera_id": camera_id, "camera_name": "Integration test frame"})
    assert code == 200, (code, started)
    try:
        image = Path("backend/tests/assets/coco_phone_454404.jpg").read_bytes()
        request = urllib.request.Request(BASE + f"/cameras/{camera_id}/frames?camera_fps=0&camera_name=Integration%20test%20frame&confidence=0.25&imgsz=640&tile=640&track=false",
            data=image, method="POST", headers={"Content-Type": "image/jpeg"})
        with urllib.request.urlopen(request, timeout=90) as response:
            frame = json.loads(response.read())
        assert frame["person_detection_status"] == "available"
        assert frame["visible_people_count"] == len(frame["person_detections"])
        assert frame["visible_people_count"] == 1, f"Expected one visible person in the labeled COCO smoke image, got {frame['visible_people_count']}"
        for person in frame["person_detections"]:
            assert 0 <= person["x1"] < person["x2"] <= frame["frame_width"]
            assert 0 <= person["y1"] < person["y2"] <= frame["frame_height"]
            assert 0 <= person["confidence"] <= 1
        print("real frame:", {key: frame.get(key) for key in ("frame_width", "frame_height", "current_detection_count",
            "candidate_detection_count", "visible_people_count", "person_detection_status", "processing_ms", "verification_status")}); print("person boxes:", frame["person_detections"])
        two_people_image = Path("backend/tests/assets/coco_multi_candidate_078170.jpg").read_bytes()
        two_people_request = urllib.request.Request(BASE + f"/cameras/{camera_id}/frames?camera_fps=0&confidence=0.25&imgsz=640&tile=640&track=false",
            data=two_people_image, method="POST", headers={"Content-Type": "image/jpeg"})
        with urllib.request.urlopen(two_people_request, timeout=90) as response:
            two_people_result = json.loads(response.read())
        assert two_people_result["visible_people_count"] == 2, f"Expected two people in multi-person smoke image, got {two_people_result['visible_people_count']}"
        print("two-person smoke image:", {key: two_people_result.get(key) for key in ("visible_people_count", "person_confidence_threshold", "processing_ms")})
        code, report = call(f"/classroom/sessions/{started['session_id']}")
        assert code == 200 and report["sample_count"] == 1, (code, report)
        print(f"sample persistence: samples={report['sample_count']} people_peak={report['people_detected_peak']} phone_events={report['phone_events']}")
        for action in ("pause", "resume", "end"):
            code, result = call(f"/classroom/sessions/{started['session_id']}/action", "POST", {"action": action})
            assert code == 200, (action, code, result)
        print("lifecycle: start -> pause -> resume -> end passed")
        negative = Path("backend/tests/assets/coco_no_phone_candidate_009400.jpg").read_bytes()
        negative_request = urllib.request.Request(BASE + f"/cameras/{camera_id}/frames?camera_fps=0&confidence=0.25&imgsz=640&tile=640&track=false",
            data=negative, method="POST", headers={"Content-Type": "image/jpeg"})
        with urllib.request.urlopen(negative_request, timeout=90) as response:
            negative_result = json.loads(response.read())
        print("labeled negative image:", {key: negative_result.get(key) for key in ("candidate_detection_count", "current_detection_count", "visible_people_count", "processing_ms")})
    finally:
        code, result = call(f"/classroom/sessions/{started['session_id']}", "DELETE",
            headers={"Authorization": f"Bearer {settings.admin_token}"})
        assert code == 200 and result["deleted"], (code, result)
        print("test session cleanup: passed")


if __name__ == "__main__":
    main()




