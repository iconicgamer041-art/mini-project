"""Run honest YOLO smoke tests on supplied labeled sample images (no accuracy claims)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--source", required=True, help="Image path or directory")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--tile", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    source = Path(args.source)
    paths = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        parser.error("No images found.")
    model = YOLO(args.model)
    names = model.names; items = names.items() if isinstance(names, dict) else enumerate(names)
    phone_id = next((i for i, label in items if str(label).lower() in {"cell phone", "mobile phone", "phone", "smartphone", "cellphone"}), None)
    if phone_id is None:
        parser.error("Model has no supported phone class.")
    device = args.device if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    half = device != "cpu" and torch.cuda.get_device_capability(0)[0] >= 5
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"{path.name}: unreadable"); continue
        start = time.perf_counter()
        result = model.predict(frame, imgsz=args.imgsz, tile=args.tile or False, batch=1, conf=args.confidence, iou=0.5,
            max_det=100, classes=[phone_id], device=device, quantize=16 if half else 32, verbose=False)[0]
        if device != "cpu": torch.cuda.synchronize(0)
        print(f"{path.name}: phones={len(result.boxes)} inference_ms={(time.perf_counter()-start)*1000:.2f}")
        for box in result.boxes:
            print(f"  xyxy={[round(float(x),1) for x in box.xyxy[0].tolist()]} confidence={float(box.conf[0]):.4f}")
    print("Smoke tests do not estimate accuracy. Use evaluate_model.py with a labeled, representative test split for metrics.")


if __name__ == "__main__":
    main()
