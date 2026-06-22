"""Static QDQ INT8 quantization using representative images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def letterbox(path: Path, size: int) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"cannot read {path}")
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    resized = cv2.resize(image, (round(w * scale), round(h * scale)))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top = (size - resized.shape[0]) // 2
    left = (size - resized.shape[1]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None]


class ImageReader(CalibrationDataReader):
    def __init__(self, model: Path, directory: Path, limit: int) -> None:
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.input_name = session.get_inputs()[0].name
        shape = session.get_inputs()[0].shape
        self.size = int(shape[-1]) if isinstance(shape[-1], int) else 640
        images = [
            p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES
        ][:limit]
        if not images:
            raise ValueError(f"no calibration images found in {directory}")
        self.images = iter(images)

    def get_next(self) -> dict[str, np.ndarray] | None:
        try:
            return {self.input_name: letterbox(next(self.images), self.size)}
        except StopIteration:
            return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    model, calibration = Path(args.model), Path(args.calibration)
    output = Path(args.output) if args.output else model.with_name(model.stem + "_int8.onnx")
    if not model.is_file() or not calibration.is_dir():
        raise FileNotFoundError("model or calibration directory not found")
    reader = ImageReader(model, calibration, args.limit)
    quantize_static(
        str(model), str(output), reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    source_metadata = model.with_suffix(model.suffix + ".json")
    output_metadata = output.with_suffix(output.suffix + ".json")
    if source_metadata.is_file():
        metadata = json.loads(source_metadata.read_text(encoding="utf-8"))
        metadata["precision"] = "int8"
        metadata["source_model"] = str(model.resolve())
        output_metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print("QTYOLO_RESULT=" + json.dumps({
        "status": "completed", "path": str(output.resolve()),
        "format": "onnx", "precision": "int8",
        "source_model": str(model.resolve()),
        "source_size": model.stat().st_size, "file_size": output.stat().st_size,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
