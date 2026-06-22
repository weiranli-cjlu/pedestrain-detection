#pragma once

#include <QRectF>
#include <QString>
#include <QStringList>
#include <QVector>

struct YoloAnnotation {
    int classId = 0;
    QRectF normalizedRect;
};

class DatasetManager
{
public:
    static QStringList scanImages(const QString &directory);
    static bool readYolo(const QString &path, QVector<YoloAnnotation> *items, QString *error = nullptr);
    static bool writeYolo(const QString &path, const QVector<YoloAnnotation> &items, QString *error = nullptr);
    static bool exportDataset(const QStringList &images, const QStringList &classes,
                              const QString &destination, double trainRatio, quint32 seed,
                              QString *yamlPath, QString *error = nullptr);
};
