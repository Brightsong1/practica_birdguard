# BirdGuard: обнаружение птиц на кадрах бортовой камеры

BirdGuard — исследование готовых моделей для обнаружения птиц перед летательным аппаратом. В работе сравниваются универсальная модель YOLOv8n и специализированная CenterNet EfficientNet-B1. Обе модели проверены на одном наборе кадров без дополнительного обучения. Результаты эксперимента, примеры обнаружения и код для повторного запуска приведены в этом репозитории.

## Задача

Птица на записи бортовой камеры часто занимает всего несколько пикселей и сливается с фоном. Поэтому модель, которая распознаёт птиц на обычных фотографиях, может пропускать их в полёте. Цель проекта — сравнить готовые детекторы на таких изображениях и выбрать модель для демонстрации обнаружения птиц.

Такой детектор может быть полезен при наблюдении за птицами: он отмечает объекты на кадре и помогает специалисту просматривать записи. В рамках этой работы проверяется обнаружение; определение видов и управление полётом не рассматриваются.

## Данные и модели

Модели проверены на валидационной выборке SOD4SB. Она состоит из 879 кадров, на которых птицы отмечены прямоугольными рамками. Эта разметка позволяет сопоставить предсказания моделей с известным положением объектов и рассчитать метрики качества. Птицы разных видов объединены в один класс.

Первой была проверена YOLOv8n, обученная на COCO — наборе изображений повседневных объектов, в котором есть класс «птица». Модель пропускала большую часть птиц на выбранных кадрах. Поэтому следующим шагом стала проверка специализированного детектора CenterNet EfficientNet-B1 из проекта участников MVA2025. Его авторы использовали для обучения два набора с птицами: SOD4SB и FBD-SV.

| Материал | Источник |
|---|---|
| Описание SOD4SB | [Организаторы MVA2023](https://github.com/IIM-TTIJ/MVA2023SmallObjectDetection4SpottingBirds) |
| Данные MVA2023 | [Google Drive организаторов](https://drive.google.com/drive/folders/1vTHiIelagbzPO795yhOdNUFh9u2XxZP-?usp=share_link) |
| SOD4SB из инструкции MVA2025 | [Google Drive](https://drive.google.com/drive/u/1/folders/1cPscYgFrBiuYqmN1U2QXyh4ewWiwxUXw) |
| Код и описание обучения CenterNet | [MVA2025](https://github.com/xmba15/small_mot_bird_mva_2025) |
| Конфигурация CenterNet | [centernet_efficientnet_merged_dataset.py](https://github.com/xmba15/small_mot_bird_mva_2025/blob/master/config/centernet_efficientnet_merged_dataset.py) |
| Архив весов CenterNet | [Google Drive авторов](https://drive.google.com/file/d/1vO8pa60JwgoN6DF4QpQ9XVbPX_4e3W8X/view?usp=drive_link) |
| YOLOv8n | [Ultralytics](https://github.com/ultralytics/ultralytics) |

Для повторения эксперимента скачайте SOD4SB с разметкой, конфигурацию CenterNet и архив её весов. В архиве выберите файл `centernet_efficientnet_merged_dataset_best_coco_bbox_mAP_epoch_31.pth`. Набор FBD-SV отдельно не требуется, поскольку обучение в проекте не выполняется.

Обратите внимание: у публичной тестовой выборки MVA2023 нет открытой разметки. Для расчёта метрик нужен именно набор кадров, соответствующий `split_val_coco.json`.

## Структура

```text
src/
  convert_coco_to_yolo.py    # Подготовка разметки YOLO
  evaluate.py               # Оценка YOLOv8n
  evaluate_mva2025.py        # Оценка CenterNet по COCO
  demo.py                   # Демонстрация YOLOv8n
  demo_mva2025.py            # Демонстрация CenterNet
notebooks/birdguard_experiment.ipynb
demo/val_samples/            # 10 кадров для демонстрации
demo/predictions/            # Примеры результатов
reports/                    # Отчёты с метриками
requirements.txt
requirements-mva2025.txt
```

## Установка

Проект проверялся с Python 3.12. Откройте терминал в корне репозитория и активируйте своё виртуальное окружение. Если планируется запуск на видеокарте, сначала установите подходящую сборку PyTorch по [инструкции PyTorch](https://pytorch.org/get-started/locally/), затем установите зависимости проекта:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-mva2025.txt
python -m ipykernel install --user --name birdguard --display-name "Python (BirdGuard)"
```

Для просмотра notebook выберите установленное ядро `Python (BirdGuard)`. Список версий библиотек доступен в [reports/environment.json](reports/environment.json).

## Подготовка файлов

Распакуйте изображения и разметку, а затем разместите конфигурацию и веса модели в следующих каталогах:

```text
data/sod4sb/
  annotations/split_val_coco.json
  images/                         # Кадры, перечисленные в JSON
models/mva2025/
  centernet_efficientnet_merged_dataset.py
  centernet_efficientnet_merged_dataset_best_coco_bbox_mAP_epoch_31.pth
```

Следующие переменные задают расположение файлов. Они используются и в командах ниже, и в notebook:

```bash
export BIRDGUARD_DATA_ROOT="$PWD/data/sod4sb"
export BIRDGUARD_IMAGE_ROOT="$BIRDGUARD_DATA_ROOT/images"
export BIRDGUARD_MODEL_ROOT="$PWD/models"
export BIRDGUARD_CONFIG="$BIRDGUARD_MODEL_ROOT/mva2025/centernet_efficientnet_merged_dataset.py"
export BIRDGUARD_CHECKPOINT="$BIRDGUARD_MODEL_ROOT/mva2025/centernet_efficientnet_merged_dataset_best_coco_bbox_mAP_epoch_31.pth"
export BIRDGUARD_DEVICE="cuda:0"
```

Если данные хранятся в другом месте, измените соответствующие пути. Для запуска на процессоре укажите `BIRDGUARD_DEVICE=cpu`. Открывайте Jupyter или VS Code из этого же терминала, чтобы notebook получил заданные настройки.

Пути для notebook можно также сохранить в `.birdguard.local.json` в корне проекта. Этот файл не попадает в Git. Используйте в нём те же имена параметров, что и в примере выше. Если параметр задан и в файле, и в окружении, будет использовано значение из окружения. После изменения путей повторно выполните первую кодовую ячейку.

## Оценка YOLOv8n

Перед запуском YOLO нужно преобразовать исходную разметку в её формат. Первая команда создаёт файлы с координатами птиц и описание выборки, вторая запускает оценку модели:

```bash
python src/convert_coco_to_yolo.py \
  --images "$BIRDGUARD_IMAGE_ROOT" \
  --annotations "$BIRDGUARD_DATA_ROOT/annotations/split_val_coco.json" \
  --output "$BIRDGUARD_DATA_ROOT/prepared_val/yolo_coco" \
  --no-copy-images

python src/evaluate.py \
  --weights yolov8n.pt \
  --data "$BIRDGUARD_DATA_ROOT/prepared_val/yolo_coco/dataset.yaml" \
  --split val --imgsz 1280 --batch 1 \
  --device "$BIRDGUARD_DEVICE" \
  --project results --name yolov8n_baseline \
  --output results/yolov8n_baseline.json
```

При первом запуске веса YOLOv8n скачиваются автоматически. Если они уже загружены, вместо `yolov8n.pt` можно указать путь к файлу.

## Оценка CenterNet

CenterNet использует исходную COCO-разметку, поэтому преобразование данных для неё не требуется:

```bash
python src/evaluate_mva2025.py \
  --images "$BIRDGUARD_IMAGE_ROOT" \
  --annotations "$BIRDGUARD_DATA_ROOT/annotations/split_val_coco.json" \
  --config "$BIRDGUARD_CONFIG" \
  --checkpoint "$BIRDGUARD_CHECKPOINT" \
  --output results/mva2025_efficientnet_val.json \
  --device "$BIRDGUARD_DEVICE"
```

Команда обрабатывает все 879 кадров и сохраняет результаты в JSON. Для короткой проверки можно добавить `--limit 10`. Такой запуск полезен для проверки окружения, но для получения итоговых метрик нужен полный прогон.

## Результаты

По результатам полного прогона CenterNet обнаруживает птиц заметно лучше YOLOv8n. Значения из сохранённых отчётов [YOLOv8n](reports/metrics_yolov8n_baseline.json) и [CenterNet](reports/metrics_mva2025_full.json) приведены ниже.

| Модель | Precision | Recall | mAP@50 | mAP@50:95 |
|---|---:|---:|---:|---:|
| YOLOv8n | 0.4359 | 0.0841 | 0.0882 | 0.0254 |
| CenterNet EfficientNet-B1 | — | — | 0.5121 | 0.1842 |

Основные показатели для сравнения — mAP@50 и mAP@50:95. Они учитывают как обнаружение птиц, так и совпадение предсказанных рамок с разметкой. Precision и Recall дополнительно приведены для YOLOv8n; в отчёте CenterNet эти показатели отдельно не рассчитывались.

| Дополнительная метрика CenterNet | Значение |
|---|---:|
| mAP@75 | 0.0722 |
| mAP, small / medium / large | 0.1843 / 0.1635 / 0.1393 |
| AR@1 / AR@10 / AR@100 | 0.0885 / 0.2845 / 0.3406 |
| AR, small / medium / large | 0.3521 / 0.2494 / 0.3000 |

При расчёте mAP@50 достаточно совпадения рамок по IoU не ниже 0.5. Показатель mAP@50:95 учитывает несколько порогов, вплоть до 0.95, и предъявляет более строгие требования к координатам. AR характеризует полноту обнаружения при заданном ограничении числа предсказаний на кадр.

По результатам сравнения основной моделью проекта выбрана CenterNet. Она использована в демонстрации обнаружения птиц. При этом модель пропускает часть объектов, а при более строгих требованиях к положению рамок качество заметно снижается. У мелких птиц даже небольшая ошибка в координатах существенно влияет на оценку.

## Демонстрация

```bash
python src/demo_mva2025.py \
  --source demo/val_samples \
  --config "$BIRDGUARD_CONFIG" \
  --checkpoint "$BIRDGUARD_CHECKPOINT" \
  --output demo/output/centernet \
  --device "$BIRDGUARD_DEVICE" --conf 0.35
```

Для видео замените `--source` на путь к существующему MP4, AVI, MOV или MKV. Пример результата:

![Рамки обнаруженных птиц](demo/predictions/05828_pred.jpg)

## Notebook и FPS

[Notebook](notebooks/birdguard_experiment.ipynb) содержит просмотр разметки, запуск обеих моделей, измерение FPS и таблицу метрик. Выберите ядро `Python (BirdGuard)` и выполняйте ячейки последовательно. Полный перерасчёт включается флагами `RUN_FULL_EVALUATION` и `RUN_YOLO_EVALUATION`. При отключённых флагах читаются сохранённые отчёты.

В notebook также можно измерить скорость обработки кадров. Для этого изображения заранее загружаются в память, а модель выполняет несколько пробных запусков. Затем измеряется время обработки и рассчитывается FPS — число кадров в секунду. Чтение с диска и сохранение изображений в этот замер не входят. Результат вместе с характеристиками устройства сохраняется в `results/benchmark_fps.json`.

## Ограничения

Результаты относятся к выбранной части SOD4SB. Влияние освещения, фона, размытия и размера птиц в кадре в этой работе отдельно не исследовалось. Также не проверялось возможное пересечение оценочных кадров с данными, на которых авторы обучали CenterNet.

Испытания на борту БПЛА в объём работы не входили. Замер FPS на настольном компьютере характеризует скорость только на использованном устройстве.

Условия использования датасета и весов следует уточнять у их авторов по ссылкам в разделе «Данные и модели».

## Возможные направления развития

Обнаружение птиц может использоваться в системах наблюдения и предупреждения об их появлении перед летательным аппаратом. Для такого применения представляют интерес испытания с конкретной фронтальной камерой, замеры на бортовом вычислителе и отслеживание объектов между кадрами. Эти направления выходят за пределы выполненного эксперимента.

## Примечания к реализации

- Для YOLO используется индекс класса `bird`, равный 14. В созданном YAML поля `train` и `val` указывают на один каталог; файл предназначен для оценки.
- В исходном JSON содержится 2 865 аннотаций, включая одну повторяющуюся рамку в `01975.jpg`. Ultralytics удаляет этот дубль и учитывает 2 864 объекта, тогда как COCOeval читает исходную разметку. Кроме того, библиотеки по-разному подготавливают изображения и рассчитывают метрики. Это следует учитывать при сопоставлении результатов.
- CenterNet запускается с `mmcv-lite` и адаптацией кода загрузки. Такой способ проверен для выбранной модели. При загрузке весов используется `weights_only=False`; скачивайте их из указанного источника.
- При оценке CenterNet сохраняется до 100 предсказаний на кадр. Порог уверенности 0.35 используется только для отображения рамок в демонстрации.
