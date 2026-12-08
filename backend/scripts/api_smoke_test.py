"""Submit labeled COCO sample frames to a running local FastAPI detector."""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000/api/v1")
    parser.add_argument("--images", default="backend/tests/assets")
    args = parser.parse_args()
    root = Path(args.images)
    cases = [("positive", root / "coco_phone_454404.jpg"), ("multiple-phone", root / "coco_multi_candidate_078170.jpg"), ("negative", root / "coco_no_phone_candidate_009400.jpg")]
    health = json.loads(urllib.request.urlopen(f"{args.api}/health", timeout=30).read())
    print(f"model_ready={health['model_ready']} model={health['model']} device={health['device']} fp16={health['fp16']}")
    if not health["model_ready"]:
        raise SystemExit(health.get("error") or "Model unavailable")
    for label, path in cases:
        frame = cv2.imread(str(path))
        if frame is None:
            raise SystemExit(f"Could not read {path}")
        height, width = frame.shape[:2]
        body = path.read_bytes()
        payload = None
        for index in range(5):
            req = urllib.request.Request(f"{args.api}/cameras/api-smoke-{label}/frames?camera_fps=30&confidence=0.25&imgsz=640&tile=640&confirm_frames=3&cooldown_seconds=60", data=body, headers={"Content-Type": "image/jpeg"}, method="POST")
            try:
                payload = json.loads(urllib.request.urlopen(req, timeout=60).read())
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    time.sleep(0.1); continue
                raise
        if payload is None:
            raise SystemExit(f"No inference response for {label} case")
        for detection in payload["detections"]:
            assert 0 <= detection["x1"] < detection["x2"] <= width
            assert 0 <= detection["y1"] < detection["y2"] <= height
            assert 0 <= detection["confidence"] <= 1
        scores = [d["confidence_percent"] for d in payload["detections"]]
        print(f"{label}: image={path.name} size={width}x{height} expected_phones={'2' if label == 'multiple-phone' else '1' if label == 'positive' else '0'} current={payload['current_detection_count']} candidates={payload['candidate_detection_count']} confidence_percent={scores} processing_ms={payload['processing_ms']} processing_fps={payload['processing_fps']} gpu_memory_mb={payload['gpu_memory_used_mb']} events_on_last_frame={payload['events_created']}")


if __name__ == "__main__":
    main()
