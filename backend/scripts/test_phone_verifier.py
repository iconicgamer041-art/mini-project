"""Evaluate phone detector proposals plus the crop verifier on labeled images.

Preferred input is a CSV manifest with image,x1,y1,x2,y2,label rows; multiple
objects may share an image. Labels: phone, calculator, remote, power_bank,
tablet, wallet, other. A simple one-target-per-image folder mode is also kept.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.app.verification import PhoneVerifier  # noqa: E402

CLASS_ALIASES = {"phone": "mobile phone", "calculator": "calculator", "remote": "TV remote control",
    "power_bank": "power bank", "tablet": "small tablet", "wallet": "wallet", "other": "other electronic device"}


def box_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return intersection / (area_a + area_b - intersection) if area_a + area_b > intersection else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="CSV relative to dataset root: image,x1,y1,x2,y2,label; multiple object rows/image supported")
    parser.add_argument("--model", type=Path, default=ROOT / "backend" / "models" / "yolo26n.pt")
    parser.add_argument("--detector-confidence", type=float, default=0.001)
    parser.add_argument("--verifier-threshold", type=float, default=0.45)
    parser.add_argument("--margin", type=float, default=0.08)
    parser.add_argument("--output", type=Path, default=ROOT / "backend" / "tests" / "reports" / "verifier-evaluation.json")
    args = parser.parse_args()
    device = "0" if torch.cuda.is_available() else "cpu"
    detector = YOLO(str(args.model))
    pairs = detector.names.items() if isinstance(detector.names, dict) else enumerate(detector.names)
    phone_id = next((int(i) for i, name in pairs if str(name).lower() in {"cell phone", "mobile phone", "phone", "smartphone"}), None)
    if phone_id is None:
        raise RuntimeError("Detector weights do not contain a cell phone class.")
    verifier = PhoneVerifier(f"cuda:{device}" if device != "cpu" else "cpu", args.verifier_threshold, args.margin)
    verifier.load()
    if not verifier.ready:
        raise RuntimeError(f"Verifier unavailable: {verifier.error}")
    results: list[dict] = []
    counts = Counter()

    if args.manifest:
        grouped: dict[str, list[dict]] = defaultdict(list)
        with (args.dataset / args.manifest).open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                label = row["label"].strip().lower()
                if label not in CLASS_ALIASES:
                    raise ValueError(f"Unsupported label {label!r}; use one of {', '.join(CLASS_ALIASES)}")
                grouped[row["image"]].append({"box": tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2")), "label": CLASS_ALIASES[label]})
        for relative_path, ground_truth in grouped.items():
            path = args.dataset / relative_path
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Could not read labeled image: {path}")
            prediction = detector.predict(frame, device=device, classes=[phone_id], conf=args.detector_confidence, imgsz=640, verbose=False)[0]
            boxes = [tuple(map(float, box)) for box in prediction.boxes.xyxy.cpu().numpy()]
            classifications = verifier.classify_many(frame, boxes)
            pairs = sorted(((box_iou(box, truth["box"]), di, gi) for di, box in enumerate(boxes) for gi, truth in enumerate(ground_truth)), reverse=True)
            detection_to_truth: dict[int, int] = {}
            used_truth: set[int] = set()
            for overlap, di, gi in pairs:
                if overlap < 0.30:
                    break
                if di not in detection_to_truth and gi not in used_truth:
                    detection_to_truth[di] = gi
                    used_truth.add(gi)
            accepted_phone_truths: set[int] = set()
            for di, item in enumerate(classifications):
                if not item.accepted:
                    continue
                gi = detection_to_truth.get(di)
                if gi is not None and ground_truth[gi]["label"] == "mobile phone":
                    accepted_phone_truths.add(gi)
                    counts["correct_phone_detections"] += 1
                elif gi is not None and ground_truth[gi]["label"] == "calculator":
                    counts["calculators_incorrectly_detected_as_phones"] += 1
                else:
                    counts["other_false_positives"] += 1
            for gi, truth in enumerate(ground_truth):
                if truth["label"] == "mobile phone":
                    counts["labeled_phones"] += 1
                    if gi not in accepted_phone_truths:
                        counts["missed_phones"] += 1
                elif truth["label"] == "calculator":
                    counts["labeled_calculators"] += 1
            results.append({"image": relative_path, "ground_truth": ground_truth, "phone_candidates": len(boxes),
                "candidates": [{"box": box, "verifier_label": item.label, "verifier_score": item.score,
                    "verifier_margin": item.margin, "accepted_phone": item.accepted,
                    "matched_truth_index": detection_to_truth.get(index)} for index, (box, item) in enumerate(zip(boxes, classifications))]})
        metric_note = "Object-level results from labeled boxes; matches use IoU >= 0.30."
    else:
        for folder, expected in CLASS_ALIASES.items():
            for path in sorted((args.dataset / folder).glob("*")):
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                frame = cv2.imread(str(path))
                if frame is None:
                    continue
                prediction = detector.predict(frame, device=device, classes=[phone_id], conf=args.detector_confidence, imgsz=640, verbose=False)[0]
                boxes = [tuple(map(float, box)) for box in prediction.boxes.xyxy.cpu().numpy()]
                classifications = verifier.classify_many(frame, boxes)
                accepted = [item for item in classifications if item.accepted]
                counts["images"] += 1
                if expected == "mobile phone":
                    counts["labeled_phones"] += 1
                    counts["correct_phone_detections"] += bool(accepted)
                    counts["missed_phones"] += not bool(accepted)
                elif expected == "calculator":
                    counts["labeled_calculators"] += 1
                    counts["calculators_incorrectly_detected_as_phones"] += bool(accepted)
                else:
                    counts["other_negative_images"] += 1
                    counts["other_false_positives"] += bool(accepted)
                results.append({"image": str(path.relative_to(args.dataset)), "ground_truth": expected,
                    "phone_candidates": len(classifications), "accepted_phones": len(accepted),
                    "verification": [{"label": item.label, "score": item.score, "margin": item.margin, "accepted": item.accepted} for item in classifications]})
        metric_note = "Image-level one-target-per-image smoke evaluation."

    if not results:
        raise SystemExit("No labeled rows or images found. Add a held-out labeled test split before evaluation.")
    tp = counts["correct_phone_detections"]
    fp = counts["calculators_incorrectly_detected_as_phones"] + counts["other_false_positives"]
    fn = counts["missed_phones"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    report = {"detector": str(args.model), "verifier": verifier.model_id, "detector_candidate_threshold": args.detector_confidence,
        "verifier_score_threshold": args.verifier_threshold, "verifier_margin": args.margin, "counts": dict(counts),
        "precision": precision, "recall": recall,
        "f1": 2*precision*recall/(precision+recall) if precision is not None and recall is not None and precision+recall else None,
        "results": results, "note": metric_note + " Measurements only describe these labels; they are not classroom performance claims."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
