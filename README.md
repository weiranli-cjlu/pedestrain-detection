# Qt YOLO 图像标注、训练与推理系统（WSL/Linux）

本项目是一个 Qt 6/C++17 桌面应用，包含数据集管理、矩形框标注、YOLO
CPU 训练、ONNX 导出与量化、OpenCV DNN 推理、SQLite 持久化和历史查询。

构建系统仅面向 WSL/Linux，直接使用系统安装的 Qt 6 和 OpenCV。C++ 编译与
Python 环境相互独立：Qt Creator 的普通 Build 不会下载 Python 依赖。

## 环境依赖

Ubuntu/Debian：

```bash
sudo apt update
sudo apt install -y build-essential cmake make \
  qt6-base-dev qt6-base-dev-tools libqt6sql6-sqlite \
  libopencv-dev python3 python3-venv
curl -LsSf https://astral.sh/uv/install.sh | sh
```

检查环境：

```bash
cmake --version
g++ --version
uv --version
cmake --find-package -DNAME=OpenCV -DCOMPILER_ID=GNU \
  -DLANGUAGE=CXX -DMODE=EXIST
```

项目需要 Qt 6.5 或更高版本，以及带 `core`、`imgproc`、`imgcodecs`、`dnn`
组件的 OpenCV。

## 使用 Qt Creator 构建

1. 从 WSL 中启动 Qt Creator，打开项目根目录的 `CMakeLists.txt`。
2. 选择 `WSL Debug` 或 `WSL Release` CMake Preset。
3. 选择 `QtYoloSystem` 作为运行目标，然后点击 Build/Run。

Preset 使用 `Unix Makefiles`，无需 Ninja 或 pkg-config。普通构建只编译 C++
应用，不会执行 `uv sync`。Preset 还会清空 `CPATH`、`CPLUS_INCLUDE_PATH`
和 `C_INCLUDE_PATH`，避免 GCC 16 因 `/usr/include` 被重复注入而无法解析
`#include_next <stdlib.h>`。

首次使用训练、导出或量化功能前，在 Qt Creator 的构建目标中单独构建：

```text
QtYoloPythonEnvironment
```

也可以在终端运行：

```bash
cmake --preset wsl-debug
cmake --build --preset wsl-python
```

该目标执行 `uv sync --frozen`，使用项目内：

```text
.venv/
.uv-cache/
```

Python 依赖固定为 CPU 版 PyTorch，不安装 CUDA/NVIDIA 包。

## 命令行构建

使用 Preset：

```bash
cmake --preset wsl-debug
cmake --build --preset wsl-debug
ctest --preset wsl-debug
```

或使用兼容脚本：

```bash
chmod +x scripts/*.sh
./scripts/build.sh
./scripts/run.sh
./scripts/test.sh
```

脚本默认使用 `Unix Makefiles` 和 `Release` 构建。可通过环境变量调整：

```bash
BUILD_TYPE=Debug BUILD_DIR=build-debug ./scripts/build.sh
```

## Python 环境与测试

手动准备环境：

```bash
UV_CACHE_DIR="$PWD/.uv-cache" \
UV_PROJECT_ENVIRONMENT="$PWD/.venv" \
uv sync --frozen
```

运行 Python 测试：

```bash
UV_CACHE_DIR="$PWD/.uv-cache" \
UV_PROJECT_ENVIRONMENT="$PWD/.venv" \
uv run --frozen pytest
```

## 部署

```bash
./scripts/deploy.sh
cd dist
./run.sh
```

部署目录包含应用程序和 Python 资源。目标 WSL/Linux 系统仍需安装兼容的
Qt 6、OpenCV、Qt SQLite 插件、uv 和图形环境；Python 环境可在
`dist/resources` 中执行 `uv sync --frozen` 创建。

## 使用顺序

1. 在“数据集管理”中选择图片目录并扫描。
2. 添加类别，在“图像标注”中拖拽创建标注框。
3. 生成 YOLO 数据集。
4. 使用 CPU 训练 YOLO 模型。
5. 将 `best.pt` 导出为 ONNX，并按需执行 INT8 静态量化。
6. 在“图像推理”中选择推理后端：
   - C++ / OpenCV DNN：支持 ONNX。
   - Python / Ultralytics：支持 PT 和 ONNX，使用 CPU 异步推理。
7. 两种后端的结果均写入 `results/` 和 SQLite，可在推理历史中查看后端、
   检测结果并恢复预览。

标注框左上角显示“类别编号 · 类别名称”。顶部类别下拉框用于设置新建框的
类别；如需修改已有标注，先选中一个或多个框，再点击“修改选中类别”。
滚轮缩放，中键拖动平移，Delete 删除选中标注。撤销与重做支持工具栏按钮，
也可使用 Ctrl+Z 撤销、Ctrl+Shift+Z 或 Ctrl+Y 重做。标注使用标准 YOLO
`class_id x_center y_center width height` 格式。

## Qt Creator 故障排查

如果错误路径仍指向旧目录（例如 `build/Desktop_Debug`），说明 Qt Creator
仍在使用改造前的构建配置：

1. 在 Projects > Build Settings 中选择 `WSL Debug` 或 `WSL Release`。
2. 删除旧的 Desktop Kit 构建配置，或执行 Build > Clear CMake Configuration。
3. 确认 Build directory 是 `build/wsl-debug` 或 `build/wsl-release`。
4. 重新运行 CMake，再执行 Rebuild。

若看到 `cstdlib: fatal error: stdlib.h: No such file or directory`，不要把
`/usr/include` 手工添加到 C/C++ include path；它本来就是 GCC 的默认系统路径。
