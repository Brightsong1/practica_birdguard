# BirdGuard: обнаружение птиц с фронтальной камеры летательного аппарата

## Аннотация

Проект посвящён исследованию готовых моделей компьютерного зрения для обнаружения небольших птиц на изображениях, полученных фронтальной камерой движущегося беспилотного летательного аппарата. Работа выполняется без дообучения моделей. Основное решение — предобученный детектор CenterNet с EfficientNet из проекта MVA2025. YOLOv8n с весами COCO используется как baseline для сравнительного анализа.

Результатом проекта являются воспроизводимый эксперимент, рассчитанные метрики и демонстрация инференса. Разработка законченного бортового приложения, оценка расстояния до объекта и управление траекторией летательного аппарата в область работы не входят.

## Исследовательский вопрос

Насколько готовая специализированная модель обнаружения птиц переносится на изображения с фронтальной камеры летательного аппарата без дополнительного обучения?

## Данные и модели

Для оценки используется датасет SOD4SB / Drone2021, содержащий изображения с малыми птицами и COCO-аннотации bounding box. Исходная страница датасета доступна в [официальном репозитории SOD4SB](https://github.com/IIM-TTIJ/MVA2023SmallObjectDetection4SpottingBirds). Основной checkpoint CenterNet обучен авторами MVA2025 на объединённых данных SOD4SB и FBD-SV. Веса скачиваются из [архива авторов на Google Drive](https://drive.google.com/file/d/1vO8pa60JwgoN6DF4QpQ9XVbPX_4e3W8X/view?usp=drive_link), официальный код находится в [репозитории MVA2025](https://github.com/xmba15/small_mot_bird_mva_2025). Описание FBD-SV и команды получения данных приведены в [README проекта MVA2025](https://github.com/xmba15/small_mot_bird_mva_2025#readme).

Выбранный checkpoint:

```text
centernet_efficientnet_merged_dataset_best_coco_bbox_mAP_epoch_31.pth
```

## Структура репозитория

```text
birdguard/
├── src/
│   ├── convert_coco_to_yolo.py
│   ├── evaluate.py
│   ├── evaluate_mva2025.py
│   ├── demo.py
│   └── demo_mva2025.py
├── demo/val_samples/
├── notebooks/birdguard_experiment.ipynb
├── requirements.txt
├── requirements-mva2025.txt
└── README.md
```

## Установка

Из корня репозитория:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-mva2025.txt
```

## Подготовка данных и весов

Создайте каталоги данных вне репозитория либо используйте любое другое расположение:

```bash
export PROJECT_ROOT="$(pwd)"
export DATA_ROOT="${PROJECT_ROOT}/data"
export MODEL_ROOT="${PROJECT_ROOT}/models"
mkdir -p "$DATA_ROOT" "$MODEL_ROOT" "$PROJECT_ROOT/results" "$PROJECT_ROOT/demo/output"
```

Скачайте SOD4SB из источника организаторов или из предоставленного архива. Требуются изображения и архив аннотаций, содержащий `split_val_coco.json`. Распакуйте их в следующую структуру:

```text
data/sod4sb/
├── images/
└── annotations/split_val_coco.json
```

Скачайте архив весов MVA2025 по ссылке выше и распакуйте выбранный checkpoint:

```text
models/mva2025/centernet_efficientnet_merged_dataset_best_coco_bbox_mAP_epoch_31.pth
```

Конфигурационный файл `centernet_efficientnet_merged_dataset.py` можно получить из каталога `config` [репозитория MVA2025](https://github.com/xmba15/small_mot_bird_mva_2025/tree/main/config) и разместить, например, в `models/mva2025/`.

## Подготовка YOLO baseline

Этот этап нужен только для сравнительного эксперимента:

```bash
python src/convert_coco_to_yolo.py \
  --images "$DATA_ROOT/sod4sb/images" \
  --annotations "$DATA_ROOT/sod4sb/annotations/split_val_coco.json" \
  --output "$DATA_ROOT/sod4sb/prepared_val/yolo_coco" \
  --no-copy-images
```

## Baseline YOLOv8

Для baseline используются готовые веса `yolov8n.pt`:

```bash
python src/evaluate.py \
  --weights yolov8n.pt \
  --data "$DATA_ROOT/sod4sb/prepared_val/yolo_coco/dataset.yaml" \
  --split val \
  --imgsz 1280 \
  --batch 1 \
  --project "$PROJECT_ROOT/results" \
  --name yolov8n_baseline
```

На подготовленной validation-части из 879 кадров и 2 864 корректных bounding box baseline показал:

| Метрика | Значение |
|---|---:|
| Precision | 0.4359 |
| Recall | 0.0841 |
| mAP@50 | 0.0882 |
| mAP@50:95 | 0.0254 |

## Основной эксперимент CenterNet MVA2025

### Обоснование выбора

Сначала была проверена универсальная YOLOv8n с COCO-весами. Низкое значение mAP@50 показало, что модель недостаточно хорошо переносится на мелкие объекты в условиях съёмки с летательного аппарата. Затем был найден официальный репозиторий MVA2025, содержащий готовые специализированные CenterNet checkpoint для обнаружения птиц. Для эксперимента выбран checkpoint с EfficientNet.

Таким образом, CenterNet MVA2025 является основной моделью, а YOLOv8n — контрольным baseline.

### Расчёт метрик

```bash
python src/evaluate_mva2025.py \
  --images "$DATA_ROOT/sod4sb/prepared_val/source_images" \
  --annotations "$DATA_ROOT/sod4sb/annotations/split_val_coco.json" \
  --config "$MODEL_ROOT/mva2025/centernet_efficientnet_merged_dataset.py" \
  --checkpoint "$MODEL_ROOT/mva2025/centernet_efficientnet_merged_dataset_best_coco_bbox_mAP_epoch_31.pth" \
  --output "$PROJECT_ROOT/results/mva2025_efficientnet_val.json" \
  --device cuda:0
```

### Итоговые метрики

Полный прогон выполнен на всех 879 validation-кадрах.

| Метрика | Значение |
|---|---:|
| mAP@50:95 | 0.1842 |
| mAP@50 | 0.5121 |
| mAP@75 | 0.0722 |
| mAP, small | 0.1843 |
| mAP, medium | 0.1635 |
| mAP, large | 0.1393 |
| AR@1 | 0.0885 |
| AR@10 | 0.2845 |
| AR@100 | 0.3406 |
| AR, small | 0.3521 |
| AR, medium | 0.2494 |
| AR, large | 0.3000 |


## Демонстрация

Демонстрация основной модели на изображении или каталоге изображений:

```bash
python src/demo_mva2025.py \
  --source demo/val_samples \
  --config "$MODEL_ROOT/mva2025/centernet_efficientnet_merged_dataset.py" \
  --checkpoint "$MODEL_ROOT/mva2025/centernet_efficientnet_merged_dataset_best_coco_bbox_mAP_epoch_31.pth" \
  --output "$PROJECT_ROOT/demo/output/mva2025" \
  --device cuda:0 \
  --conf 0.35
```

Для видео укажите путь к видеофайлу в параметре `--source`. Поддерживаются контейнеры MP4, AVI, MOV и MKV:

```bash
export PROJECT_ROOT="$(pwd)"
export MODEL_ROOT="$PROJECT_ROOT/models"

# Если модели находятся в другом каталоге, укажите его явно:
# export MODEL_ROOT="/path/to/models"

python src/demo_mva2025.py \
  --source path/to/input_video.mp4 \
  --config "$MODEL_ROOT/mva2025/centernet_efficientnet_merged_dataset.py" \
  --checkpoint "$MODEL_ROOT/mva2025/centernet_efficientnet_merged_dataset_best_coco_bbox_mAP_epoch_31.pth" \
  --output "$PROJECT_ROOT/demo/output/mva2025_video" \
  --device cuda:0 \
  --conf 0.35
```

Результат сохраняется в виде MP4 в указанном каталоге. При запуске на CPU обработка видеопотока может выполняться медленно.

Для запуска baseline используется `src/demo.py`. Результаты сохраняются в каталог, указанный параметром `--output`.

## Notebook

Ноутбук `notebooks/birdguard_experiment.ipynb` содержит академически оформленную последовательность эксперимента:

1. описание задачи и ограничений данных;
2. статистику validation-части;
3. результаты baseline YOLOv8;
4. обоснование поиска специализированной модели MVA2025;
5. запуск готового CenterNet checkpoint без дообучения;
6. команду полного расчёта COCO-метрик;
7. интерпретацию применимости результата.

В notebook необходимо изменить значения `DATA_ROOT`, `CONFIG` и `CHECKPOINT` в соответствии со структурой каталогов конкретной системы.

## Ограничения и интерпретация

Результат на SOD4SB не доказывает универсальность для всех камер и летательных аппаратов. На качество могут влиять разрешение, фокусное расстояние, высота полёта, освещение, фон, скорость движения и степень размытия. Для практического применения потребуются отдельные испытания на данных целевой камеры, оценка задержки, трекинг объектов и анализ безопасности.

