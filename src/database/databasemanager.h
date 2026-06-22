#pragma once

#include <QSqlDatabase>
#include <QString>
#include <QVariantMap>
#include <QVector>

class DatabaseManager
{
public:
    explicit DatabaseManager(const QString &path = {});
    ~DatabaseManager();

    bool initialize(QString *error = nullptr);
    QSqlDatabase database() const;
    QString path() const;
    bool addDetection(qint64 taskId, const QVariantMap &item, QString *error = nullptr);
    qint64 createInferenceTask(const QString &imagePath, const QString &resultPath,
                               const QString &modelPath, const QString &backend,
                               double elapsedMs, QString *error = nullptr);
    qint64 createTrainTask(const QString &datasetPath, const QString &parametersJson,
                           const QString &logPath, const QString &resultDir = {},
                           QString *error = nullptr);
    bool finishTrainTask(qint64 taskId, const QString &status, const QVariantMap &metrics,
                         const QString &resultDir = {}, QString *error = nullptr);
    qint64 addModel(qint64 trainTaskId, const QVariantMap &model, QString *error = nullptr);
    qint64 upsertDataset(const QString &name, const QString &rootDir, QString *error = nullptr);
    qint64 upsertImage(qint64 datasetId, const QString &path, int width, int height,
                       QString *error = nullptr);
    bool replaceAnnotations(qint64 imageId, const QVector<QVariantMap> &items,
                            QString *error = nullptr);

private:
    bool exec(const QString &sql, QString *error);
    QString m_path;
    QString m_connectionName;
    QSqlDatabase m_db;
};
