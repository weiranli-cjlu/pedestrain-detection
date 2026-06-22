"""Train an Ultralytics detector and emit machine-readable final metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="train")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not Path(args.data).is_file():
        raise FileNotFoundError(f"dataset.yaml not found: {args.data}")
    model = YOLO(args.model)
    result = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        lr0=args.lr0,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )
    metrics = getattr(result, "results_dict", {}) or {}
    summary = {
        "status": "completed",
        "save_dir": str(result.save_dir),
        "best": str(Path(result.save_dir) / "weights" / "best.pt"),
        "last": str(Path(result.save_dir) / "weights" / "last.pt"),
        "precision": metrics.get("metrics/precision(B)"),
        "recall": metrics.get("metrics/recall(B)"),
        "map50": metrics.get("metrics/mAP50(B)"),
        "map5095": metrics.get("metrics/mAP50-95(B)"),
    }
    print("QTYOLO_RESULT=" + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
