from pathlib import Path

import pytest


def test_project_scripts_exist() -> None:
    root = Path(__file__).parents[2]
    for name in (
        "train_yolo.py", "export_onnx.py", "quantize_onnx.py",
        "validate_onnx.py", "infer_yolo.py",
    ):
        assert (root / "python" / name).is_file()


def test_letterbox_shape(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    from python.quantize_onnx import letterbox

    path = tmp_path / "sample.jpg"
    cv2.imwrite(str(path), np.zeros((100, 200, 3), dtype=np.uint8))
    assert letterbox(path, 640).shape == (1, 3, 640, 640)


def test_quantization_type_mapping() -> None:
    from onnxruntime.quantization import QuantType
    from python.quantize_onnx import quantization_types

    assert quantization_types("int8") == (QuantType.QInt8, QuantType.QInt8)
    assert quantization_types("uint8") == (QuantType.QUInt8, QuantType.QInt8)


def test_quantization_default_output_paths(tmp_path: Path) -> None:
    from python.quantize_onnx import default_output_path

    model = tmp_path / "model.onnx"
    assert default_output_path(model, "int8") == tmp_path / "model_int8.onnx"
    assert default_output_path(model, "uint8") == tmp_path / "model_uint8.onnx"


def test_quantization_cli_defaults_to_int8() -> None:
    from python.quantize_onnx import build_parser

    args = build_parser().parse_args(["--model", "model.onnx", "--calibration", "images"])
    assert args.quant_type == "int8"


def test_python_inference_model_validation(tmp_path: Path) -> None:
    from python.infer_yolo import validate_model_path

    model = tmp_path / "model.pt"
    model.write_bytes(b"test")
    assert validate_model_path(model) == model
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"test")
    assert validate_model_path(onnx) == onnx
    with pytest.raises(ValueError):
        validate_model_path(tmp_path / "model.engine")


def test_python_inference_detection_conversion() -> None:
    import numpy as np
    from python.infer_yolo import detections_from_result

    class Tensor:
        def __init__(self, value):
            self.value = np.asarray(value)

        def cpu(self):
            return self

        def tolist(self):
            return self.value.tolist()

    class Boxes:
        xyxy = Tensor([[10.2, 20.4, 50.8, 80.9]])
        conf = Tensor([0.875])
        cls = Tensor([1])

    class Result:
        boxes = Boxes()
        names = {0: "person", 1: "bicycle"}

    assert detections_from_result(Result()) == [{
        "class_id": 1,
        "class_name": "bicycle",
        "confidence": 0.875,
        "x": 10,
        "y": 20,
        "w": 41,
        "h": 61,
    }]


def test_python_inference_empty_detections() -> None:
    from python.infer_yolo import detections_from_result

    class Result:
        boxes = None
        names = {}

    assert detections_from_result(Result()) == []
