"""Демонстрация инференса готового CenterNet MVA2025 на кадрах."""

from __future__ import annotations

import argparse
import cv2
import numpy as np
from pathlib import Path

from evaluate_mva2025 import normalize_device, prepare_legacy_stack


def parse_args() -> argparse.Namespace:
    """Разбирает параметры командной строки для запуска демонстрации."""
    parser = argparse.ArgumentParser(description=__doc__)
    # Источником может быть отдельное изображение, каталог изображений или видеофайл.
    parser.add_argument("--source", type=Path, required=True)
    # Конфигурация описывает архитектуру CenterNet, checkpoint содержит её веса.
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    # В эту директорию записываются изображения или обработанное видео.
    parser.add_argument("--output", type=Path, required=True)
    # Для GPU используется формат cuda:0, для CPU — cpu.
    parser.add_argument("--device", default="cuda:0")
    # Объекты с меньшей уверенностью не отображаются на результирующем кадре.
    parser.add_argument("--conf", type=float, default=0.35)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # В исходном проекте MVA2025 используются устаревшие зависимости.
    # Функция подготавливает совместимый режим инференса до импорта MMDetection.
    prepare_legacy_stack()
    from mmdet.apis import inference_detector, init_detector

    # Модель загружается один раз, после чего применяется ко всем кадрам источника.
    model = init_detector(
        str(args.config), str(args.checkpoint), device=normalize_device(args.device)
    )
    args.output.mkdir(parents=True, exist_ok=True)

    def draw_predictions(image, result):
        """Наносит на изображение рамки птиц и оценки уверенности модели."""
        # Результаты MMDetection переводятся с GPU в NumPy для работы OpenCV.
        boxes = result.bboxes.detach().cpu().numpy()
        scores = result.scores.detach().cpu().numpy()
        for box, score in zip(boxes, scores):
            # Порог позволяет убрать слабые срабатывания с демонстрационного кадра.
            if score < args.conf:
                continue
            # CenterNet возвращает координаты левого верхнего и правого нижнего углов.
            x1, y1, x2, y2 = np.round(box).astype(int)
            # OpenCV использует порядок цветов BGR; зелёная рамка хорошо заметна на кадре.
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 0), 3)
            cv2.putText(
                image,
                f"bird {score:.2f}",
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )
        return image

    # Для видео инференс выполняется последовательно над каждым кадром.
    if args.source.is_file() and args.source.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        capture = cv2.VideoCapture(str(args.source))
        if not capture.isOpened():
            raise RuntimeError(f"Не удалось открыть видео: {args.source}")

        # Сохраняем исходную частоту и разрешение, чтобы результат не менял длительность.
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        output_path = args.output / f"{args.source.stem}_mva2025.mp4"
        # Кодек mp4v обеспечивает запись обработанных кадров в контейнер MP4.
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        frame_index = 0
        while True:
            success, image = capture.read()
            if not success:
                # False означает конец файла или ошибку чтения очередного кадра.
                break
            # Для видео передаём в MMDetection уже загруженный массив изображения.
            result = inference_detector(model, image).pred_instances
            writer.write(draw_predictions(image, result))
            frame_index += 1
            if frame_index % 25 == 0:
                print(f"Обработано кадров: {frame_index}", flush=True)
        capture.release()
        writer.release()
        print(f"Результат сохранён: {output_path}")
        return

    # Для каталога обрабатываются JPG-файлы; для отдельного файла создаётся список из одного элемента.
    sources = sorted(args.source.glob("*.jpg")) if args.source.is_dir() else [args.source]
    for image_path in sources:
        # Изображение читается для последующей отрисовки, а путь передаётся модели
        # для применения её штатного pipeline предобработки.
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Пропуск нечитаемого изображения: {image_path}")
            continue
        result = inference_detector(model, str(image_path)).pred_instances
        # Каждый результат сохраняется отдельно, чтобы можно было сравнить кадр до и после инференса.
        cv2.imwrite(
            str(args.output / f"{image_path.stem}_mva2025.jpg"),
            draw_predictions(image, result),
        )


if __name__ == "__main__":
    main()
