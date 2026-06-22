"""Load and benchmark an ONNX model with synthetic input."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()
    model = Path(args.model)
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]
    if len(shape) == 4:
        shape[-2] = shape[-2] if shape[-2] > 1 else 640
        shape[-1] = shape[-1] if shape[-1] > 1 else 640
    data = np.zeros(shape, dtype=np.float32)
    session.run(None, {inp.name: data})
    start = time.perf_counter()
    for _ in range(args.runs):
        outputs = session.run(None, {inp.name: data})
    elapsed = (time.perf_counter() - start) * 1000 / args.runs
    print("QTYOLO_RESULT=" + json.dumps({
        "status": "valid", "path": str(model.resolve()),
        "input": inp.name, "shape": shape,
        "outputs": [list(o.shape) for o in outputs],
        "average_ms": round(elapsed, 2),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
