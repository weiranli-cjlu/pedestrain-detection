#include "../src/infer/onnxdetector.h"

#include <QApplication>
#include <QDebug>

int main(int argc, char **argv)
{
    QApplication app(argc, argv);
    if (argc != 3) {
        qCritical() << "usage: QtYoloInferSmoke model.onnx image.jpg";
        return 2;
    }
    OnnxDetector detector;
    QString error;
    if (!detector.load(QString::fromLocal8Bit(argv[1]), &error)) {
        qCritical().noquote() << error;
        return 3;
    }
    QImage image(QString::fromLocal8Bit(argv[2]));
    if (image.isNull()) return 4;
    QImage rendered;
    const auto detections = detector.detect(image, .25f, .45f, &rendered, &error);
    if (!error.isEmpty()) {
        qCritical().noquote() << error;
        return 5;
    }
    qInfo() << "inference succeeded, detections:" << detections.size();
    return 0;
}
