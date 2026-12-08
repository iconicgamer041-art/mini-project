"""Fine-tune a COCO-pretrained YOLO model on a labeled classroom phone dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="YOLO dataset YAML; recommend one class named cell phone")
    parser.add_argument("--model", default="yolo26n.pt", help="yolo26n.pt, yolo26s.pt, or a local .pt checkpoint")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="CUDA device index, or cpu")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = Path(args.data).resolve()
    if not data.is_file():
        parser.error(f"dataset YAML not found: {data}")
    model = YOLO(args.model)
    model.train(data=str(data), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, device=args.device,
        workers=args.workers, half=args.device != "cpu", tile=True, project="runs/classroom-phone", name=Path(args.model).stem)
    print("Training finished. Validate best.pt on a held-out, labeled classroom test split before deployment.")


if __name__ == "__main__":
    main()
