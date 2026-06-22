"""Run Ultralytics inference and emit a QtYolo structured result."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


SUPPORTED_MODEL_SUFFIXES = {".pt", ".onnx"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--output", required=True)
    return parser


def validate_model_path(path: str | Path) -> Path:
    model = Path(path)
    if model.suffix.lower() not in SUPPORTED_MODEL_SUFFIXES:
        raise ValueError("Python 推理仅支持 .pt 和 .onnx 模型")
    if not model.is_file():
        raise FileNotFoundError(model)
    return model


def detections_from_result(result: Any) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    boxes = result.boxes
    if boxes is None:
        return detections
    names = result.names
    for xyxy, confidence, class_id in zip(
        boxes.xyxy.cpu().tolist(),
        boxes.conf.cpu().tolist(),
        boxes.cls.cpu().tolist(),
    ):
        x1, y1, x2, y2 = xyxy
        index = int(class_id)
        if isinstance(names, dict):
            class_name = str(names.get(index, f"class_{index}"))
        else:
            class_name = str(names[index]) if index < len(names) else f"class_{index}"
        detections.append({
            "class_id": index,
            "class_name": class_name,
            "confidence": float(confidence),
            "x": int(round(x1)),
            "y": int(round(y1)),
            "w": int(round(x2 - x1)),
            "h": int(round(y2 - y1)),
        })
    return detections


def main() -> None:
    args = build_parser().parse_args()
    model_path = validate_model_path(args.model)
    image_path = Path(args.image)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    start = time.perf_counter()
    results = model.predict(
        source=str(image_path),
        conf=args.confidence,
        iou=args.nms,
        device="cpu",
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000
    if not results:
        raise RuntimeError("Python 推理未返回结果")

    result = results[0]
    plotted = result.plot()
    try:
        import cv2

        if not cv2.imwrite(str(output_path), plotted):
            raise RuntimeError(f"无法保存结果图片：{output_path}")
    except ImportError:
        from PIL import Image

        Image.fromarray(plotted[..., ::-1]).save(output_path)

    payload = {
        "status": "completed",
        "backend": "python",
        "model_path": str(model_path.resolve()),
        "image_path": str(image_path.resolve()),
        "result_path": str(output_path.resolve()),
        "elapsed_ms": round(elapsed_ms, 3),
        "detections": detections_from_result(result),
    }
    print("QTYOLO_RESULT=" + json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
