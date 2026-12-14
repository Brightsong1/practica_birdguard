"""Оценка детектора YOLO на подготовленном датасете Ultralytics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    """Выполняет валидацию и при необходимости сохраняет показатели в JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--device", default=None, help="0, 1 или cpu")
    parser.add_argument("--project", default="results")
    parser.add_argument("--name", default="yolov8n_baseline")
    parser.add_argument("--output", type=Path, help="JSON с итоговыми метриками")
    args = parser.parse_args()

    model = YOLO(args.weights)
    # Низкий порог сохраняет предсказания для построения precision-recall кривой.
    metrics = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        device=args.device,
        project=args.project,
        name=args.name,
        plots=True,
        save_json=True,
    )
    if args.output:
        report = {
            "model": "YOLOv8n COCO pretrained",
            "image_size": args.imgsz,
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nИтоговые метрики")
    print(f"precision: {metrics.box.mp:.4f}")
    print(f"recall:    {metrics.box.mr:.4f}")
    print(f"mAP@50:    {metrics.box.map50:.4f}")
    print(f"mAP@50:95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
