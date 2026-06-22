#include "onnxdetector.h"

#include <QPainter>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <memory>

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

struct OnnxDetector::Impl {
    cv::dnn::Net net;
    bool loaded = false;
    QString path;
    int inputSize = 640;
};

bool OnnxDetector::load(const QString &modelPath, QString *error)
{
    m_impl = std::make_shared<Impl>();
    m_classNames = m_fallbackClassNames;
    try {
        QFile metadataFile(modelPath + ".json");
        if (metadataFile.open(QIODevice::ReadOnly)) {
            QJsonParseError parseError;
            const QJsonDocument document = QJsonDocument::fromJson(metadataFile.readAll(), &parseError);
            if (parseError.error == QJsonParseError::NoError && document.isObject()) {
                const QJsonObject metadata = document.object();
                m_impl->inputSize = metadata.value("input_size").toInt(640);
                const QJsonObject names = metadata.value("names").toObject();
                QStringList modelClassNames;
                for (int i = 0; names.contains(QString::number(i)); ++i) {
                    const QString name = names.value(QString::number(i)).toString();
                    if (name.isEmpty()) {
                        modelClassNames.clear();
                        break;
                    }
                    modelClassNames << name;
                }
                if (!modelClassNames.isEmpty() && modelClassNames.size() == names.size())
                    m_classNames = modelClassNames;
            }
        } else {
            QFile modelFile(modelPath);
            if (modelFile.open(QIODevice::ReadOnly)) {
                const QString binary = QString::fromLatin1(modelFile.readAll());
                const QRegularExpression matchExpression(R"(imgsz.{0,16}\[(\d+))",
                    QRegularExpression::DotMatchesEverythingOption);
                const auto match = matchExpression.match(binary);
                if (match.hasMatch()) m_impl->inputSize = match.captured(1).toInt();
            }
        }
        m_impl->net = cv::dnn::readNetFromONNX(modelPath.toStdString());
        m_impl->net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        m_impl->net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        m_impl->loaded = true;
        m_impl->path = modelPath;
        return true;
    } catch (const cv::Exception &e) {
        if (error) *error = QString::fromStdString(e.what());
        return false;
    }
}

QVector<Detection> OnnxDetector::detect(const QImage &source, float threshold, float nmsThreshold,
                                        QImage *rendered, QString *error)
{
    QVector<Detection> result;
    if (!m_impl || !m_impl->loaded) { if (error) *error = "尚未加载模型"; return result; }
    QImage rgb = source.convertToFormat(QImage::Format_RGB888);
    cv::Mat image(rgb.height(), rgb.width(), CV_8UC3, rgb.bits(), rgb.bytesPerLine());
    const int input = m_impl->inputSize;
    const float scale = qMin(input / float(image.cols), input / float(image.rows));
    const int nw = qRound(image.cols * scale), nh = qRound(image.rows * scale);
    const int left = (input - nw) / 2, top = (input - nh) / 2;
    cv::Mat resized, canvas(input, input, CV_8UC3, cv::Scalar(114,114,114));
    cv::resize(image, resized, cv::Size(nw, nh));
    resized.copyTo(canvas(cv::Rect(left, top, nw, nh)));
    cv::Mat blob = cv::dnn::blobFromImage(canvas, 1.0 / 255.0, cv::Size(input,input), cv::Scalar(), true, false);
    m_impl->net.setInput(blob);
    cv::Mat output = m_impl->net.forward();
    if (output.dims == 3) output = output.reshape(1, output.size[1]);
    if (output.rows < output.cols) cv::transpose(output, output);

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;
    for (int i = 0; i < output.rows; ++i) {
        const float *row = output.ptr<float>(i);
        cv::Mat classScores(1, output.cols - 4, CV_32F, const_cast<float *>(row + 4));
        cv::Point classPoint; double score;
        cv::minMaxLoc(classScores, nullptr, &score, nullptr, &classPoint);
        if (score < threshold) continue;
        const float x = (row[0] - row[2] / 2 - left) / scale;
        const float y = (row[1] - row[3] / 2 - top) / scale;
        boxes.emplace_back(qRound(x), qRound(y), qRound(row[2] / scale), qRound(row[3] / scale));
        scores.push_back(float(score));
        classIds.push_back(classPoint.x);
    }
    std::vector<int> keep;
    cv::dnn::NMSBoxesBatched(boxes, scores, classIds, threshold, nmsThreshold, keep);
    *rendered = source.convertToFormat(QImage::Format_RGB888);
    QPainter painter(rendered);
    painter.setPen(QPen(QColor("#40d9ff"), 3));
    for (int index : keep) {
        QRect box(boxes[index].x, boxes[index].y, boxes[index].width, boxes[index].height);
        box = box.intersected(rendered->rect());
        Detection d{classIds[index], className(classIds[index]), scores[index], box};
        result.append(d);
        painter.drawRect(box);
        painter.drawText(box.topLeft() + QPoint(2, -4), QString("%1 %2").arg(d.className).arg(d.confidence, 0, 'f', 2));
    }
    return result;
}

void OnnxDetector::setClassNames(const QStringList &names)
{
    m_fallbackClassNames = names;
    m_classNames = names;
}

QString OnnxDetector::className(int classId) const
{
    return classId >= 0 && classId < m_classNames.size()
        ? m_classNames[classId] : QString("class_%1").arg(classId);
}

QVariantMap OnnxDetector::metadata() const
{
    return {
        {"available", available()},
        {"loaded", m_impl && m_impl->loaded},
        {"path", m_impl ? m_impl->path : QString()},
        {"inputSize", m_impl ? m_impl->inputSize : 640},
        {"classCount", m_classNames.size()}
    };
}

bool OnnxDetector::available() const
{
    return true;
}
