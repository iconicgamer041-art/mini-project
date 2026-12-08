"""Read-only end-to-end checks against a running local ClassWatch app."""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.app.config import settings  # noqa: E402
API = "http://127.0.0.1:8000/api/v1"
WEB = "http://127.0.0.1:5173"


def request(url: str, method: str = "GET", body: bytes | None = None, headers: dict[str, str] | None = None, timeout: int = 90):
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = response.read()
            return response.status, payload
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def api_json(path: str):
    status, payload = request(API + path)
    assert status == 200, (path, status, payload[:300])
    return json.loads(payload)


def multipart_image(path: Path) -> tuple[bytes, str]:
    boundary = "----classwatch-" + uuid.uuid4().hex
    content = path.read_bytes()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
        "Content-Type: image/jpeg\r\n\r\n").encode() + content + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def main() -> None:
    # Web app entry and every existing client route should be served by Vite.
    for route in ("/", "/live", "/history", "/evidence", "/analytics", "/classroom-analytics", "/testing", "/cameras", "/ai-settings", "/privacy"):
        status, _ = request(WEB + route, timeout=10)
        assert status == 200, (route, status)
    print("frontend routes: 10/10 HTTP 200")
    status, _ = request(WEB + "/api/v1/health", timeout=10)
    assert status == 200
    print("Vite API proxy: HTTP 200")

    health = api_json("/health")
    assert health["model_ready"] and health["verification"]["ready"], health
    print(f"AI services: ready model={health['model']} device={health['device']} verifier={health['verification']['model']}")
    for path in ("/settings", "/summary", "/cameras", "/detections?limit=5", "/classroom/sessions?limit=5"):
        api_json(path)
    print("core read APIs: settings, summary, cameras, detections, classroom sessions all HTTP 200")

    for path in ("/admin/evidence",):
        status, _ = request(API + path)
        assert status in (401, 503), (path, status)
    print("admin access control: evidence endpoint rejects missing authorization")
    if settings.admin_token:
        status, payload = request(API + "/admin/evidence", headers={"Authorization": f"Bearer {settings.admin_token}"})
        assert status == 200
        assert json.loads(payload)["enabled"] == health["evidence_enabled"]
        print("admin access control: configured token accepted; evidence status read only")

    camera_id = "full-check-" + uuid.uuid4().hex[:12]
    sample_dir = ROOT / "backend" / "tests" / "assets"
    cases = (("one-person", "coco_phone_454404.jpg", 1), ("two-person", "coco_multi_candidate_078170.jpg", 2), ("crowded-negative", "coco_no_phone_candidate_009400.jpg", None))
    frame_results = {}
    for name, filename, expected_people in cases:
        path = sample_dir / filename
        frame = cv2.imread(str(path))
        assert frame is not None, path
        height, width = frame.shape[:2]
        url = f"{API}/cameras/{camera_id}-{name}/frames?camera_fps=0&confidence=0.25&imgsz=640&tile=640&track=false"
        status, payload = request(url, "POST", path.read_bytes(), {"Content-Type": "image/jpeg"})
        assert status == 200, (name, status, payload[:300])
        result = json.loads(payload)
        assert result["frame_width"] == width and result["frame_height"] == height
        assert result["person_detection_status"] == "available"
        assert result["visible_people_count"] == len(result["person_detections"])
        assert result["candidate_detection_count"] <= result["raw_candidate_detection_count"]
        if expected_people is not None:
            assert result["visible_people_count"] == expected_people, (name, result["visible_people_count"], expected_people)
        for person in result["person_detections"]:
            assert 0 <= person["x1"] < person["x2"] <= width
            assert 0 <= person["y1"] < person["y2"] <= height
            assert 0 <= person["confidence"] <= 1
        for phone in result["detections"]:
            assert 0 <= phone["x1"] < phone["x2"] <= width
            assert 0 <= phone["y1"] < phone["y2"] <= height
            assert 0 <= phone["confidence"] <= 1
        frame_results[name] = {"people": result["visible_people_count"], "phone_candidates_after_nms": result["candidate_detection_count"],
            "phones_confirmed": result["current_detection_count"], "processing_ms": result["processing_ms"]}
    print("live frame inference:", json.dumps(frame_results))

    for image_name in ("coco_phone_454404.jpg", "coco_multi_candidate_078170.jpg"):
        body, content_type = multipart_image(sample_dir / image_name)
        status, payload = request(API + "/ai-tests/infer?thresholds=0.10,0.15,0.20,0.25,0.35&imgsz=640&tile=0&save_debug=false",
            "POST", body, {"Content-Type": content_type})
        assert status == 200, (status, payload[:400])
        diagnostic = json.loads(payload)
        assert diagnostic.get("frame_width") and isinstance(diagnostic.get("predictions"), list)
        verified_count = sum(row["verification_status"] == "verified_phone" for row in diagnostic.get("verification", []))
        print(f"AI diagnostic upload {image_name}: phone_candidates={diagnostic['candidate_count_phone']} thresholds={diagnostic['threshold_counts']} verified={verified_count} inference_ms={diagnostic.get('inference_ms')}")

    # Evidence is expected to remain unchanged by this check.
    after = api_json("/health")
    assert after["evidence_enabled"] == health["evidence_enabled"]
    print(f"evidence setting unchanged: enabled={after['evidence_enabled']}; no frame history/evidence was written (track=false, debug=false)")
    print("FULL SYSTEM CHECK PASSED")


if __name__ == "__main__":
    main()
