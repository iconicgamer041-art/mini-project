"""Evaluate phone-only YOLO labels and print measured detection/performance metrics."""
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
import yaml
from ultralytics import YOLO


def resolve_images(data_yaml: Path) -> list[tuple[Path, Path]]:
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(config.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    test = Path(config["test"])
    image_dir = test if test.is_absolute() else root / test
    if image_dir.is_file() and image_dir.suffix.lower() == ".txt":
        image_paths = [Path(line.strip()) for line in image_dir.read_text().splitlines() if line.strip()]
    else:
        image_paths = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    pairs = []
    for image in image_paths:
        # YOLO image path convention: .../images/test/a.jpg -> .../labels/test/a.txt
        parts = list(image.parts)
        image_index = next((i for i in range(len(parts) - 1, -1, -1) if parts[i].lower() == "images"), None)
        label_parts = parts.copy()
        if image_index is not None:
            label_parts[image_index] = "labels"
            label = Path(*label_parts).with_suffix(".txt")
        else:
            label = image.with_suffix(".txt")
        pairs.append((image, label))
    return pairs


def read_labels(path: Path, width: int, height: int) -> list[list[float]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing ground-truth label file {path}; create an empty file for a verified negative image.")
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        values = [float(v) for v in line.split()]
        if len(values) >= 5:
            class_id, cx, cy, w, h = values[:5]
            if int(class_id) != 0:
                raise ValueError(f"Expected phone-only class id 0 in {path}, found {class_id}.")
            boxes.append([(cx-w/2)*width, (cy-h/2)*height, (cx+w/2)*width, (cy+h/2)*height])
    return boxes


def iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros(0)
    left = np.maximum(box[0], boxes[:, 0]); top = np.maximum(box[1], boxes[:, 1])
    right = np.minimum(box[2], boxes[:, 2]); bottom = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, right-left) * np.maximum(0, bottom-top)
    area_a = max(0, box[2]-box[0]) * max(0, box[3]-box[1])
    area_b = np.maximum(0, boxes[:, 2]-boxes[:, 0]) * np.maximum(0, boxes[:, 3]-boxes[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="YOLO dataset YAML with test image path and phone boxes labeled class 0")
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--tile", type=int, default=640, help="0 disables tiled inference; supported by recent Ultralytics versions")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--confidences", default=None, help="Optional comma-separated threshold sweep, e.g. 0.10,0.15,0.20,0.25,0.35")
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    pairs = resolve_images(Path(args.data).resolve())
    if not pairs:
        parser.error("No test images found at the configured dataset test path.")
    model = YOLO(args.model)
    names = model.names
    phone_id = next((i for i, name in (names.items() if isinstance(names, dict) else enumerate(names)) if str(name).lower() in {"cell phone", "mobile phone", "phone", "smartphone", "cellphone"}), None)
    if phone_id is None:
        # A custom one-class phone detector uses class index 0.
        if len(names) == 1:
            phone_id = 0
        else:
            parser.error("Selected model contains no phone class.")
    use_cuda = args.device != "cpu" and torch.cuda.is_available()
    device = args.device if use_cuda else "cpu"
    fp16 = use_cuda and torch.cuda.get_device_capability(0)[0] >= 5
    options = {"imgsz": args.imgsz, "conf": min(args.confidence, 0.001), "iou": args.iou, "max_det": 100,
        "classes": [phone_id], "device": device, "quantize": 16 if fp16 else 32, "verbose": False}
    if args.tile:
        options["tile"] = args.tile
        options["batch"] = 1
    # Warm every distinct input size so the measured sample set is not dominated
    # by cuDNN's first-use algorithm selection for each rectangular shape.
    warmup_frames: dict[tuple[int, int], np.ndarray] = {}
    for image_path, _ in pairs:
        candidate = cv2.imread(str(image_path))
        if candidate is not None:
            warmup_frames.setdefault(candidate.shape[:2], candidate)
    for warm_frame in warmup_frames.values():
        for _ in range(args.warmup):
            model.predict(warm_frame, **options)
    if use_cuda:
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
    y_true: list[bool] = []; scores: list[float] = []; labels: list[bool] = []
    latencies: list[float] = []
    process = psutil.Process()
    cpu_before = process.cpu_times()
    wall_before = time.perf_counter()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(0)
    all_truth = 0
    for image_path, label_path in pairs:
        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"Skipping unreadable image: {image_path}"); continue
        height, width = frame.shape[:2]
        truth = np.asarray(read_labels(label_path, width, height), dtype=np.float32).reshape(-1, 4)
        all_truth += len(truth)
        start = time.perf_counter()
        prediction = model.predict(frame, **options)[0]
        if use_cuda:
            torch.cuda.synchronize(0)
        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)
        pred_boxes = prediction.boxes.xyxy.cpu().numpy()
        pred_scores = prediction.boxes.conf.cpu().numpy()
        pred_labels = np.zeros(len(pred_boxes), dtype=bool)
        matched = set()
        for pred_index in np.argsort(-pred_scores):
            if len(truth):
                overlaps = iou_one(pred_boxes[pred_index], truth)
                target_index = int(np.argmax(overlaps))
                hit = overlaps[target_index] >= 0.5 and target_index not in matched
                if hit:
                    matched.add(target_index)
            else:
                hit = False
            y_true.append(bool(hit)); scores.append(float(pred_scores[pred_index])); pred_labels[pred_index] = True
        labels.extend(pred_labels.tolist())
    # Thresholded precision / recall / F1 from the same unfiltered prediction sweep.
    thresholds = [float(value) for value in args.confidences.split(",")] if args.confidences else [args.confidence]
    order = np.argsort(-np.asarray(scores)) if scores else []
    sorted_tp = np.cumsum(np.asarray(y_true)[order]) if scores else np.array([])
    sorted_fp = np.cumsum(~np.asarray(y_true)[order]) if scores else np.array([])
    rec_curve = sorted_tp / max(1, all_truth)
    prec_curve = sorted_tp / np.maximum(sorted_tp + sorted_fp, 1e-9)
    ap50 = float(np.mean([np.max(prec_curve[rec_curve >= recall_point]) if np.any(rec_curve >= recall_point) else 0 for recall_point in np.linspace(0, 1, 101)])) if all_truth else 0.0
    wall = time.perf_counter() - wall_before
    cpu_after = process.cpu_times()
    cpu_percent = (cpu_after.user + cpu_after.system - cpu_before.user - cpu_before.system) / max(wall, 1e-9) * 100
    print(f"model={args.model} device={device} fp16={fp16} imgsz={args.imgsz} tile={args.tile or 'off'} images={len(pairs)} labels={all_truth}")
    for threshold in thresholds:
        tp_threshold = sum(1 for ok, score in zip(y_true, scores) if ok and score >= threshold)
        fp_threshold = sum(1 for ok, score in zip(y_true, scores) if not ok and score >= threshold)
        fn_threshold = max(0, all_truth - tp_threshold)
        precision = tp_threshold / (tp_threshold + fp_threshold) if tp_threshold + fp_threshold else 0.0
        recall = tp_threshold / all_truth if all_truth else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        print(f"confidence={threshold:.2f} tp={tp_threshold} fp={fp_threshold} fn={fn_threshold} precision={precision:.4f} recall={recall:.4f} f1={f1:.4f} mAP50={ap50:.4f} iou_match=0.50")
    if latencies:
        median = statistics.median(latencies)
        average = statistics.mean(latencies)
        print(f"latency_ms_average={average:.2f} latency_ms_median={median:.2f} latency_ms_p95={float(np.percentile(latencies,95)):.2f} processing_fps_from_average={1000/average:.2f}")
    else:
        print("latency=not measured (increase dataset beyond warmup images)")
    print(f"cpu_process_percent_avg={cpu_percent:.1f}")
    if use_cuda:
        print(f"gpu={torch.cuda.get_device_name(0)} gpu_peak_allocated_mb={torch.cuda.max_memory_allocated(0)/1048576:.1f}")
    else:
        print("gpu=not used")
    if all_truth == 0:
        print("WARNING: test labels contain no phone boxes; precision/recall/F1/mAP are not meaningful.")


if __name__ == "__main__":
    main()
