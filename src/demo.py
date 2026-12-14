"""Запуск обнаружения птиц на изображении, папке или видео."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    """Загружает YOLO и сохраняет предсказания класса bird для указанного источника."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", type=Path, default=Path("demo-output"))
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    model = YOLO(args.weights)
    # Остальные классы COCO исключаются, чтобы отображать только птиц.
    model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        classes=[14],  # Идентификатор категории bird в COCO.
        save=True,
        save_txt=True,
        project=str(args.output.parent),
        name=args.output.name,
        exist_ok=True,
        verbose=True,
    )
    print(f"Результаты сохранены: {args.output}")


if __name__ == "__main__":
    main()
