#pragma once

#include <QImage>
#include <QRect>
#include <QString>
#include <QStringList>
#include <QVariantMap>
#include <QVector>
#include <memory>

struct Detection {
    int classId = -1;
    QString className;
    float confidence = 0;
    QRect box;
};

class OnnxDetector
{
public:
    bool load(const QString &modelPath, QString *error = nullptr);
    QVector<Detection> detect(const QImage &image, float confidence, float nms,
                              QImage *rendered, QString *error = nullptr);
    bool available() const;
    void setClassNames(const QStringList &names);
    QString className(int classId) const;
    QVariantMap metadata() const;

private:
    struct Impl;
    std::shared_ptr<Impl> m_impl;
    QStringList m_fallbackClassNames;
    QStringList m_classNames;
};
