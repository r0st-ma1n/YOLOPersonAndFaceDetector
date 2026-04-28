from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
Frame = np.ndarray


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Обнаружение людей или лиц на изображении, видео или с веб-камеры с помощью YOLO11."
    )
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="Путь к файлу модели YOLO11. Пример: yolo11n.pt или yolo11n-face.pt",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Источник данных: путь к изображению/видео или индекс камеры. По умолчанию 0.",
    )
    parser.add_argument(
        "--target-class",
        default="person",
        help="Класс для фильтрации: person или face. Должен существовать в выбранной модели.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Порог уверенности детекции.",
    )
    return parser


def normalize_names(model: YOLO) -> dict[int, str]:
    names: list[str] | dict[int, str] = model.names
    if isinstance(names, list):
        normalized_names: dict[int, str] = {index: str(name) for index, name in enumerate(names)}
        return normalized_names

    normalized_names = {int(index): str(name) for index, name in names.items()}
    return normalized_names


def resolve_target_class(model: YOLO, target_class: str) -> int:
    names = normalize_names(model)
    normalized_target = target_class.strip().lower()

    for class_id, class_name in names.items():
        if class_name.lower() == normalized_target:
            return class_id

    supported_classes = ", ".join(sorted(names.values()))
    raise ValueError(
        f"Класс '{target_class}' не найден в модели. Доступные классы: {supported_classes}"
    )


def validate_args(conf: float, source: str) -> None:
    if not 0.0 <= conf <= 1.0:
        raise ValueError("Порог уверенности --conf должен быть в диапазоне от 0 до 1.")

    if source != "0" and not source.isdigit() and not Path(source).exists():
        raise FileNotFoundError(f"Указанный источник не найден: {source}")


def draw_detections(
    frame: Frame,
    boxes: list[Any],
    names: dict[int, str],
    count: int,
    label_name: str,
) -> Frame:
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        confidence = float(box.conf[0])
        class_id = int(box.cls[0])
        label = f"{names[class_id]} {confidence:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 0),
            2,
        )

    cv2.putText(
        frame,
        f"{label_name}: {count}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2,
    )
    return frame


def filter_boxes(result: Any, target_class_id: int) -> list[Any]:
    if result.boxes is None:
        return []
    return [box for box in result.boxes if int(box.cls[0]) == target_class_id]


def is_image_source(source: str) -> bool:
    return Path(source).suffix.lower() in IMAGE_EXTENSIONS


def predict_and_annotate(
    model: YOLO,
    frame: Frame,
    target_class_id: int,
    target_class_name: str,
    conf: float,
) -> tuple[Frame, int]:
    result = model.predict(frame, conf=conf, verbose=False)[0]
    names = normalize_names(model)
    filtered_boxes = filter_boxes(result, target_class_id)
    annotated = draw_detections(frame, filtered_boxes, names, len(filtered_boxes), target_class_name)
    return annotated, len(filtered_boxes)


def run_on_image(
    model: YOLO,
    source: str,
    target_class_id: int,
    target_class_name: str,
    conf: float,
) -> int:
    frame = cv2.imread(source)
    if frame is None:
        raise FileNotFoundError(f"Не удалось загрузить изображение: {source}")

    annotated, detection_count = predict_and_annotate(
        model, frame, target_class_id, target_class_name, conf
    )
    print(f"Найдено объектов класса '{target_class_name}': {detection_count}")
    cv2.imshow("YOLO11 Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return detection_count


def run_on_stream(
    model: YOLO,
    source: str,
    target_class_id: int,
    target_class_name: str,
    conf: float,
) -> None:
    capture_source = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(capture_source)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть источник: {source}")

    while True:
        success, frame = cap.read()
        if not success:
            break

        annotated, detection_count = predict_and_annotate(
            model, frame, target_class_id, target_class_name, conf
        )
        print(f"\rНайдено объектов класса '{target_class_name}': {detection_count}", end="", flush=True)
        cv2.imshow("YOLO11 Detection", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    print()
    cap.release()
    cv2.destroyAllWindows()


def main() -> int:
    parser = build_parser()
    parsed_args = parser.parse_args()

    try:
        validate_args(parsed_args.conf, parsed_args.source)
        model = YOLO(parsed_args.model)
        target_class_id = resolve_target_class(model, parsed_args.target_class)
    except Exception as exc:
        print(f"Ошибка инициализации модели: {exc}")
        return 1

    try:
        if is_image_source(parsed_args.source):
            run_on_image(
                model,
                parsed_args.source,
                target_class_id,
                parsed_args.target_class,
                parsed_args.conf,
            )
        else:
            run_on_stream(
                model,
                parsed_args.source,
                target_class_id,
                parsed_args.target_class,
                parsed_args.conf,
            )
    except Exception as exc:
        print(f"Ошибка обработки данных: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
