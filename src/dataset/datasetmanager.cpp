#include "datasetmanager.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRandomGenerator>
#include <QRegularExpression>
#include <QSaveFile>
#include <QTextStream>
#include <algorithm>

QStringList DatasetManager::scanImages(const QString &directory)
{
    QDir dir(directory);
    const QStringList filters = {"*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.JPEG", "*.PNG", "*.BMP"};
    QStringList result;
    const QFileInfoList files = dir.entryInfoList(filters, QDir::Files, QDir::Name);
    for (const QFileInfo &file : files) result << file.absoluteFilePath();
    return result;
}

bool DatasetManager::readYolo(const QString &path, QVector<YoloAnnotation> *items, QString *error)
{
    items->clear();
    QFile file(path);
    if (!file.exists()) return true;
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        if (error) *error = file.errorString();
        return false;
    }
    QTextStream in(&file);
    int lineNumber = 0;
    while (!in.atEnd()) {
        ++lineNumber;
        const QString line = in.readLine().trimmed();
        if (line.isEmpty()) continue;
        const QStringList p = line.split(QRegularExpression("\\s+"));
        if (p.size() != 5) {
            if (error) *error = QString("第 %1 行不是有效的 YOLO 标注").arg(lineNumber);
            return false;
        }
        bool ok[5];
        const int id = p[0].toInt(&ok[0]);
        const double cx = p[1].toDouble(&ok[1]);
        const double cy = p[2].toDouble(&ok[2]);
        const double w = p[3].toDouble(&ok[3]);
        const double h = p[4].toDouble(&ok[4]);
        if (!std::all_of(std::begin(ok), std::end(ok), [](bool v){ return v; })
            || id < 0 || w <= 0 || h <= 0 || cx < 0 || cx > 1 || cy < 0 || cy > 1
            || w > 1 || h > 1) {
            if (error) *error = QString("第 %1 行数值无效").arg(lineNumber);
            return false;
        }
        items->append({id, QRectF(cx - w / 2, cy - h / 2, w, h)});
    }
    return true;
}

bool DatasetManager::writeYolo(const QString &path, const QVector<YoloAnnotation> &items, QString *error)
{
    QDir().mkpath(QFileInfo(path).absolutePath());
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        if (error) *error = file.errorString();
        return false;
    }
    QTextStream out(&file);
    out.setRealNumberNotation(QTextStream::FixedNotation);
    out.setRealNumberPrecision(6);
    for (const auto &item : items) {
        const QRectF r = item.normalizedRect.normalized().intersected(QRectF(0, 0, 1, 1));
        if (r.width() <= 0 || r.height() <= 0) continue;
        out << item.classId << ' ' << r.center().x() << ' ' << r.center().y()
            << ' ' << r.width() << ' ' << r.height() << '\n';
    }
    if (!file.commit()) {
        if (error) *error = file.errorString();
        return false;
    }
    return true;
}

bool DatasetManager::exportDataset(const QStringList &sourceImages, const QStringList &classes,
                                   const QString &destination, double trainRatio, quint32 seed,
                                   QString *yamlPath, QString *error)
{
    if (sourceImages.isEmpty() || classes.isEmpty() || trainRatio <= 0 || trainRatio >= 1) {
        if (error) *error = "图片、类别或划分比例无效";
        return false;
    }
    QStringList images = sourceImages;
    QRandomGenerator random(seed);
    std::shuffle(images.begin(), images.end(), random);
    const int trainCount = qBound(1, qRound(images.size() * trainRatio), qMax(1, images.size() - 1));
    for (int i = 0; i < images.size(); ++i) {
        const QString split = i < trainCount ? "train" : "val";
        const QFileInfo source(images[i]);
        const QString imageDir = QDir(destination).filePath("images/" + split);
        const QString labelDir = QDir(destination).filePath("labels/" + split);
        QDir().mkpath(imageDir);
        QDir().mkpath(labelDir);
        const QString targetImage = QDir(imageDir).filePath(source.fileName());
        QFile::remove(targetImage);
        if (!QFile::copy(source.absoluteFilePath(), targetImage)) {
            if (error) *error = "无法复制图片：" + source.absoluteFilePath();
            return false;
        }
        const QString sourceLabel = source.dir().filePath(source.completeBaseName() + ".txt");
        const QString targetLabel = QDir(labelDir).filePath(source.completeBaseName() + ".txt");
        if (QFile::exists(sourceLabel)) QFile::copy(sourceLabel, targetLabel);
        else {
            QFile empty(targetLabel);
            if (!empty.open(QIODevice::WriteOnly)) {
                if (error) *error = empty.errorString();
                return false;
            }
        }
    }
    const QString yaml = QDir(destination).filePath("dataset.yaml");
    QSaveFile file(yaml);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        if (error) *error = file.errorString();
        return false;
    }
    QTextStream out(&file);
    out << "path: " << QDir::toNativeSeparators(QFileInfo(destination).absoluteFilePath()).replace('\\', '/') << '\n'
        << "train: images/train\nval: images/val\nnames:\n";
    for (int i = 0; i < classes.size(); ++i) {
        QString escaped = classes[i];
        escaped.replace('"', "\\\"");
        out << "  " << i << ": \"" << escaped << "\"\n";
    }
    if (!file.commit()) return false;
    if (yamlPath) *yamlPath = yaml;
    return true;
}
