"""Export an Ultralytics .pt model to fixed-shape FP32 ONNX."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    if not Path(args.model).is_file():
        raise FileNotFoundError(args.model)
    model = YOLO(args.model)
    exported = model.export(
        format="onnx", imgsz=args.imgsz, opset=args.opset,
        dynamic=False, simplify=True, half=False,
    )
    path = Path(exported)
    metadata_path = path.with_suffix(path.suffix + ".json")
    metadata_path.write_text(json.dumps({
        "input_size": args.imgsz,
        "names": model.names,
        "format": "onnx",
        "precision": "fp32",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("QTYOLO_RESULT=" + json.dumps({
        "status": "completed", "path": str(path.resolve()),
        "metadata_path": str(metadata_path.resolve()),
        "format": "onnx", "precision": "fp32",
        "input_size": args.imgsz, "file_size": path.stat().st_size,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
