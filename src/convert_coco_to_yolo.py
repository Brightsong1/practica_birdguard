"""Конвертация COCO-разметки птиц в формат Ultralytics YOLO."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import yaml


COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter",
    "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
    "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass",
    "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def parse_args() -> argparse.Namespace:
    """Задаёт входные файлы и способ размещения изображений в наборе YOLO."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--class-id", type=int, default=14, help="Индекс bird в модели Ultralytics (14)")
    parser.add_argument("--copy-images", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    """Создаёт метки YOLO и YAML-описание выборки без запуска обучения."""
    args = parse_args()
    coco = json.loads(args.annotations.read_text(encoding="utf-8"))
    images = {item["id"]: item for item in coco["images"]}
    annotations = defaultdict(list)

    # В SOD4SB используется категория bird. Для совместимости с COCO-весами
    # YOLO сохраняется индекс класса 14 (не исходный category_id COCO).
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        annotations[ann["image_id"]].append(ann["bbox"])

    image_out = args.output / "images"
    label_out = args.output / "labels"
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    converted = 0
    for image_id, image in images.items():
        filename = Path(image["file_name"])
        source = args.images / filename
        if not source.exists():
            source = args.images / filename.name
        if not source.exists():
            print(f"Изображение не найдено: {image['file_name']}")
            continue

        destination = image_out / filename.name
        if args.copy_images:
            shutil.copy2(source, destination)
        else:
            # Повторный запуск допускается, если ссылка уже ведёт на тот же кадр.
            if not destination.is_symlink() or destination.resolve() != source.resolve():
                destination.symlink_to(source.resolve())

        lines = []
        width, height = image["width"], image["height"]
        # Формат COCO: левый верхний угол и размеры. YOLO: центр и размеры,
        # нормированные по ширине и высоте кадра. Рамки нулевой площади исключаются.
        for x, y, box_width, box_height in annotations[image_id]:
            box_width = max(0.0, min(box_width, width - x))
            box_height = max(0.0, min(box_height, height - y))
            if box_width == 0 or box_height == 0:
                continue
            center_x = (x + box_width / 2) / width
            center_y = (y + box_height / 2) / height
            lines.append(
                f"{args.class_id} {center_x:.8f} {center_y:.8f} "
                f"{box_width / width:.8f} {box_height / height:.8f}"
            )
        (label_out / f"{destination.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        converted += 1

    dataset = {
        "path": str(args.output.resolve()),
        "train": "images",
        "val": "images",
        "names": {index: name for index, name in enumerate(COCO_NAMES)},
    }
    (args.output / "dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    print(f"Подготовлено изображений: {converted}")


if __name__ == "__main__":
    main()
