"""Save unfiltered YOLO predictions for phone detection debugging.

This is an inference diagnostic, not an accuracy evaluation. Use
evaluate_model.py for precision/recall/F1/mAP against labeled ground truth.
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PHONE_NAMES = {"cell phone", "mobile phone", "phone", "smartphone", "cellphone"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="backend/models/yolo26n.pt")
    parser.add_argument("--source", required=True, help="Image file or folder of images")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--tiles", default="0,640,960", help="Comma-separated native tile sizes; 0 means standard inference")
    parser.add_argument("--thresholds", default="0.10,0.15,0.20,0.25,0.35")
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="backend/storage/debug-tests")
    args = parser.parse_args()

    source = Path(args.source)
    images = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not images:
        parser.error("No test images found.")
    thresholds = [float(v) for v in args.thresholds.split(",")]
    tiles = [int(v) for v in args.tiles.split(",")]
    if any(not 0.01 <= v <= 0.99 for v in thresholds) or any(v < 0 for v in tiles):
        parser.error("Thresholds must be 0.01..0.99 and tile sizes non-negative.")

    model = YOLO(args.model)
    names = model.names
    name_for = lambda class_id: str(names.get(class_id, class_id) if isinstance(names, dict) else names[class_id])
    items = names.items() if isinstance(names, dict) else enumerate(names)
    phone_id = next((int(i) for i, name in items if str(name).strip().lower() in PHONE_NAMES), None)
    if phone_id is None:
        parser.error("Model has no COCO cell phone class.")
    device = args.device if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    half = device != "cpu" and torch.cuda.get_device_capability(0)[0] >= 5
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"model={args.model} ultralytics={__import__('ultralytics').__version__} device={device} fp16={half} phone_class_id={phone_id} class_name={name_for(phone_id)}")

    all_ms: list[float] = []
    for image_path in images:
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            print(f"SKIP unreadable image: {image_path}")
            continue
        height, width = frame.shape[:2]
        print(f"image={image_path} decoded_shape={frame.shape} dtype={frame.dtype} pixel_min={frame.min()} pixel_max={frame.max()} BGR=True")
        for tile in tiles:
            if device != "cpu":
                torch.cuda.synchronize(0)
            started = time.perf_counter()
            options = {"imgsz": args.imgsz, "conf": 0.001, "iou": 0.50, "max_det": 300,
                "device": device, "quantize": 16 if half else 32, "verbose": False, "batch": 1}
            if tile:
                options["tile"] = tile
            result = model.predict(frame, **options)[0]
            if device != "cpu":
                torch.cuda.synchronize(0)
            inference_ms = (time.perf_counter() - started) * 1000
            all_ms.append(inference_ms)
            predictions = []
            annotated = frame.copy()
            for box, score, class_id in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(int)):
                class_name = name_for(int(class_id))
                x1, y1, x2, y2 = [float(v) for v in box]
                item = {"class_id": int(class_id), "class_name": class_name, "confidence": float(score),
                    "xyxy": [x1, y1, x2, y2]}
                predictions.append(item)
                if int(class_id) != phone_id:
                    continue
                color = (70, 226, 173) if int(class_id) == phone_id else (105, 150, 235)
                cv2.rectangle(annotated, (round(x1), round(y1)), (round(x2), round(y2)), color, max(2, round(max(width, height) / 1200)))
                cv2.putText(annotated, f"{class_name} {float(score):.3f}", (round(x1), max(20, round(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.5, max(width, height) / 2500), color, 2, cv2.LINE_AA)
            phone_predictions = [p for p in predictions if p["class_id"] == phone_id]
            counts = {str(threshold): sum(p["confidence"] >= threshold for p in phone_predictions) for threshold in thresholds}
            token = uuid.uuid4().hex
            stem = f"{token}-tile-{tile or 'off'}"
            original_path = out_dir / f"{token}-original.jpg"
            annotated_path = out_dir / f"{stem}-predictions.jpg"
            result_path = out_dir / f"{stem}-predictions.json"
            if not original_path.exists():
                shutil.copyfile(image_path, original_path)
            cv2.imwrite(str(annotated_path), annotated)
            result_path.write_text(json.dumps({"image": image_path.name, "model": args.model, "device": device,
                "fp16": half, "phone_class_id": phone_id, "frame_width": width, "frame_height": height,
                "imgsz": args.imgsz, "tile": tile or None, "inference_ms": inference_ms,
                "candidate_count_all_classes": len(predictions), "phone_predictions": phone_predictions,
                "all_predictions": predictions, "phone_counts_by_threshold": counts}, indent=2), encoding="utf-8")
            print(f"  tile={tile or 'off'} inference_ms={inference_ms:.2f} candidates_all={len(predictions)} phones_raw={len(phone_predictions)} counts={counts}")
            for item in phone_predictions:
                print(f"    class_id={item['class_id']} class={item['class_name']} confidence={item['confidence']:.5f} xyxy={[round(v,1) for v in item['xyxy']]}")
            print(f"    artifacts: {annotated_path} ; {result_path}")
    if all_ms:
        print(f"inference_ms_average={statistics.mean(all_ms):.2f} min={min(all_ms):.2f} max={max(all_ms):.2f} fps_from_average={1000/statistics.mean(all_ms):.2f}")
    if device != "cpu":
        print(f"gpu={torch.cuda.get_device_name(0)} allocated_mb={torch.cuda.memory_allocated(0)/1048576:.1f} peak_allocated_mb={torch.cuda.max_memory_allocated(0)/1048576:.1f}")
    print("No accuracy metrics are computed by this diagnostic; use the labeled evaluator for those.")


if __name__ == "__main__":
    main()
