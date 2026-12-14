"""Оценка предобученного CenterNet MVA2025 по COCO-аннотациям SOD4SB."""

from __future__ import annotations

import argparse
import importlib.machinery
import json
import sys
import types
from pathlib import Path


def prepare_legacy_stack() -> None:
    """Обеспечивает совместимость inference-кода MVA2025 с используемыми версиями библиотек."""
    import torch

    # При повторном выполнении ячейки notebook обёртка не должна накапливаться.
    if getattr(torch.load, "_birdguard_trusted", False):
        return
    original_load = torch.load

    def trusted_load(*args, **kwargs):
        # Параметр отключается только для доверенного checkpoint из указанного источника.
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    trusted_load._birdguard_trusted = True
    torch.load = trusted_load

    # Для архитектуры CenterNet в режиме инференса нативные операции ниже не вызываются.
    if "mmcv._ext" not in sys.modules:
        extension_stub = types.ModuleType("mmcv._ext")
        extension_stub.__file__ = "/tmp/mmcv_ext_stub.py"
        extension_stub.__spec__ = importlib.machinery.ModuleSpec(
            "mmcv._ext", loader=None
        )
        def unsupported_operation(*args, **kwargs):
            raise RuntimeError("Архитектура требует нативные операции MMCV: установите полный MMCV.")

        extension_stub.__getattr__ = lambda name: unsupported_operation
        sys.modules["mmcv._ext"] = extension_stub


def parse_args() -> argparse.Namespace:
    """Читает пути к данным, модели и файлу результатов."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def normalize_device(device: str) -> str:
    """Преобразует числовой идентификатор GPU в формат PyTorch."""
    return f"cuda:{device}" if device.isdigit() else device


def main() -> None:
    """Получает предсказания CenterNet и оценивает их по COCO-разметке."""
    args = parse_args()
    prepare_legacy_stack()

    from mmdet.apis import inference_detector, init_detector
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco = COCO(str(args.annotations))
    image_ids = coco.getImgIds()
    if args.limit > 0:
        image_ids = image_ids[: args.limit]

    model = init_detector(
        str(args.config), str(args.checkpoint), device=normalize_device(args.device)
    )
    predictions = []
    # Модель имеет один класс; его индекс переводится в category_id разметки.
    category_ids = coco.getCatIds()
    if len(category_ids) != 1:
        raise ValueError("Ожидается разметка с единственным классом bird.")
    for index, image_id in enumerate(image_ids, start=1):
        image = coco.loadImgs([image_id])[0]
        image_path = args.images / image["file_name"]
        result = inference_detector(model, str(image_path)).pred_instances
        boxes = result.bboxes.detach().cpu().tolist()
        scores = result.scores.detach().cpu().tolist()
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = box
            predictions.append(
                {
                    "image_id": image_id,
                    "category_id": category_ids[0],
                    # COCO хранит ширину и высоту вместо второго угла рамки.
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": score,
                }
            )
        if index % 25 == 0:
            print(f"Обработано кадров: {index}/{len(image_ids)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output.with_suffix(".predictions.json")
    predictions_path.write_text(
        json.dumps(predictions, ensure_ascii=False), encoding="utf-8"
    )

    evaluation = COCOeval(coco, coco.loadRes(predictions), "bbox")
    evaluation.params.imgIds = image_ids
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    # Сохраняются все 12 стандартных показателей COCOeval.
    metric_names = [
        "mAP_50_95",
        "mAP_50",
        "mAP_75",
        "mAP_small",
        "mAP_medium",
        "mAP_large",
        "AR_1",
        "AR_10",
        "AR_100",
        "AR_small",
        "AR_medium",
        "AR_large",
    ]
    metrics = {
        "images": len(image_ids),
        "predictions": len(predictions),
        **{
            name: float(value)
            for name, value in zip(metric_names, evaluation.stats)
        },
        "output_predictions": str(predictions_path),
    }
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
