"""Process one live webcam frame through FastAPI without storing it."""
from __future__ import annotations

import json
import platform
import urllib.error
import urllib.request
import uuid

import cv2


def main() -> int:
    index = 0
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    camera = cv2.VideoCapture(index, backend)
    if not camera.isOpened():
        camera.release()
        print(f"CAMERA_UNAVAILABLE: could not open local camera index {index}; browser camera may be occupied or permission may be unavailable.")
        return 2
    try:
        ok, frame = camera.read()
    finally:
        camera.release()
    if not ok or frame is None:
        print("CAMERA_UNAVAILABLE: camera opened, but frame capture failed.")
        return 2
    height, width = frame.shape[:2]
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("OpenCV could not encode a captured frame.")
    camera_id = "live-check-" + uuid.uuid4().hex[:10]
    url = (f"http://127.0.0.1:8000/api/v1/cameras/{camera_id}/frames"
        "?camera_fps=0&confidence=0.25&imgsz=640&tile=640&track=false")
    request = urllib.request.Request(url, data=encoded.tobytes(), method="POST", headers={"Content-Type": "image/jpeg"})
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        print(f"FRAME_INFERENCE_FAILED: HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}")
        return 1
    print(json.dumps({"camera_opened": True, "frame_captured": True, "stored": False,
        "frame_width": width, "frame_height": height, "people_detected": result["visible_people_count"],
        "phone_candidates_after_nms": result["candidate_detection_count"], "phones_confirmed": result["current_detection_count"],
        "processing_ms": result["processing_ms"], "device": result["device"], "verification_status": result["verification_status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
