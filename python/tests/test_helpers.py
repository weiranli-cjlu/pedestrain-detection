from pathlib import Path

import pytest


def test_project_scripts_exist() -> None:
    root = Path(__file__).parents[2]
    for name in ("train_yolo.py", "export_onnx.py", "quantize_onnx.py", "validate_onnx.py"):
        assert (root / "python" / name).is_file()


def test_letterbox_shape(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    from python.quantize_onnx import letterbox

    path = tmp_path / "sample.jpg"
    cv2.imwrite(str(path), np.zeros((100, 200, 3), dtype=np.uint8))
    assert letterbox(path, 640).shape == (1, 3, 640, 640)
