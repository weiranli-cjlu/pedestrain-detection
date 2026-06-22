#include "databasemanager.h"

#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QSqlError>
#include <QSqlQuery>
#include <QStandardPaths>
#include <QUuid>

DatabaseManager::DatabaseManager(const QString &path)
{
    const QString base = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
    QDir().mkpath(base);
    m_path = path.isEmpty() ? QDir(base).filePath("app.db") : path;
    m_connectionName = "qtyolo-" + QUuid::createUuid().toString(QUuid::WithoutBraces);
}

DatabaseManager::~DatabaseManager()
{
    if (m_db.isValid()) {
        m_db.close();
        m_db = {};
    }
    QSqlDatabase::removeDatabase(m_connectionName);
}

bool DatabaseManager::initialize(QString *error)
{
    QDir().mkpath(QFileInfo(m_path).absolutePath());
    m_db = QSqlDatabase::addDatabase("QSQLITE", m_connectionName);
    m_db.setDatabaseName(m_path);
    if (!m_db.open()) {
        if (error) *error = m_db.lastError().text();
        return false;
    }
    QSqlQuery pragma(m_db);
    pragma.exec("PRAGMA foreign_keys=ON");

    const QStringList schema = {
        "CREATE TABLE IF NOT EXISTS dataset(id INTEGER PRIMARY KEY, name TEXT NOT NULL, root_dir TEXT NOT NULL, yaml_path TEXT, train_ratio REAL DEFAULT .8, seed INTEGER DEFAULT 42, created_at TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS class_info(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, class_index INTEGER NOT NULL UNIQUE)",
        "CREATE TABLE IF NOT EXISTS image(id INTEGER PRIMARY KEY, dataset_id INTEGER, path TEXT NOT NULL UNIQUE, width INTEGER, height INTEGER, split TEXT, FOREIGN KEY(dataset_id) REFERENCES dataset(id) ON DELETE CASCADE)",
        "CREATE TABLE IF NOT EXISTS annotation(id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL, class_id INTEGER NOT NULL, x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL, created_at TEXT NOT NULL, FOREIGN KEY(image_id) REFERENCES image(id) ON DELETE CASCADE, FOREIGN KEY(class_id) REFERENCES class_info(id))",
        "CREATE TABLE IF NOT EXISTS train_task(id INTEGER PRIMARY KEY, dataset_id INTEGER, status TEXT NOT NULL, parameters_json TEXT, log_path TEXT, result_dir TEXT, precision REAL, recall REAL, map50 REAL, map5095 REAL, started_at TEXT, finished_at TEXT)",
        "CREATE TABLE IF NOT EXISTS model(id INTEGER PRIMARY KEY, train_task_id INTEGER, name TEXT NOT NULL, format TEXT NOT NULL, precision_type TEXT NOT NULL, path TEXT NOT NULL UNIQUE, source_model_path TEXT, input_size INTEGER, file_size INTEGER, created_at TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS inference_task(id INTEGER PRIMARY KEY, image_path TEXT NOT NULL, result_path TEXT, model_path TEXT NOT NULL, backend TEXT NOT NULL DEFAULT 'cpp', elapsed_ms REAL, created_at TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS detection(id INTEGER PRIMARY KEY, task_id INTEGER NOT NULL, class_id INTEGER, class_name TEXT, confidence REAL NOT NULL, x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL, FOREIGN KEY(task_id) REFERENCES inference_task(id) ON DELETE CASCADE)"
    };
    for (const QString &sql : schema) {
        if (!exec(sql, error)) return false;
    }
    QSqlQuery defaults(m_db);
    defaults.prepare("INSERT OR IGNORE INTO class_info(name,class_index) VALUES(?,?)");
    defaults.addBindValue("object");
    defaults.addBindValue(0);
    if (!defaults.exec()) return false;
    QSqlQuery migration(m_db);
    migration.exec("ALTER TABLE model ADD COLUMN source_model_path TEXT");
    migration.exec("ALTER TABLE train_task ADD COLUMN result_dir TEXT");
    migration.exec("ALTER TABLE inference_task ADD COLUMN backend TEXT NOT NULL DEFAULT 'cpp'");
    return true;
}

bool DatabaseManager::exec(const QString &sql, QString *error)
{
    QSqlQuery query(m_db);
    if (query.exec(sql)) return true;
    if (error) *error = query.lastError().text();
    return false;
}

QSqlDatabase DatabaseManager::database() const { return m_db; }
QString DatabaseManager::path() const { return m_path; }

qint64 DatabaseManager::createInferenceTask(const QString &imagePath, const QString &resultPath,
                                            const QString &modelPath, const QString &backend,
                                            double elapsedMs, QString *error)
{
    QSqlQuery q(m_db);
    q.prepare("INSERT INTO inference_task(image_path,result_path,model_path,backend,elapsed_ms,created_at) "
              "VALUES(?,?,?,?,?,?)");
    q.addBindValue(imagePath);
    q.addBindValue(resultPath);
    q.addBindValue(modelPath);
    q.addBindValue(backend);
    q.addBindValue(elapsedMs);
    q.addBindValue(QDateTime::currentDateTimeUtc().toString(Qt::ISODate));
    if (!q.exec()) {
        if (error) *error = q.lastError().text();
        return -1;
    }
    return q.lastInsertId().toLongLong();
}

bool DatabaseManager::addDetection(qint64 taskId, const QVariantMap &d, QString *error)
{
    QSqlQuery q(m_db);
    q.prepare("INSERT INTO detection(task_id,class_id,class_name,confidence,x,y,w,h) VALUES(?,?,?,?,?,?,?,?)");
    q.addBindValue(taskId);
    q.addBindValue(d.value("classId"));
    q.addBindValue(d.value("className"));
    q.addBindValue(d.value("confidence"));
    q.addBindValue(d.value("x"));
    q.addBindValue(d.value("y"));
    q.addBindValue(d.value("w"));
    q.addBindValue(d.value("h"));
    if (q.exec()) return true;
    if (error) *error = q.lastError().text();
    return false;
}

qint64 DatabaseManager::createTrainTask(const QString &datasetPath, const QString &parametersJson,
                                        const QString &logPath, const QString &resultDir,
                                        QString *error)
{
    QSqlQuery q(m_db);
    q.prepare("INSERT INTO train_task(status,parameters_json,log_path,result_dir,started_at) "
              "VALUES('running',?,?,?,?)");
    q.addBindValue(parametersJson);
    q.addBindValue(logPath.isEmpty() ? datasetPath : logPath);
    q.addBindValue(resultDir);
    q.addBindValue(QDateTime::currentDateTimeUtc().toString(Qt::ISODate));
    if (!q.exec()) {
        if (error) *error = q.lastError().text();
        return -1;
    }
    return q.lastInsertId().toLongLong();
}

bool DatabaseManager::finishTrainTask(qint64 taskId, const QString &status,
                                      const QVariantMap &metrics, const QString &resultDir,
                                      QString *error)
{
    QSqlQuery q(m_db);
    q.prepare("UPDATE train_task SET status=?,precision=?,recall=?,map50=?,map5095=?,"
              "result_dir=CASE WHEN ?='' THEN result_dir ELSE ? END,finished_at=? WHERE id=?");
    q.addBindValue(status);
    q.addBindValue(metrics.value("precision"));
    q.addBindValue(metrics.value("recall"));
    q.addBindValue(metrics.value("map50"));
    q.addBindValue(metrics.value("map5095"));
    q.addBindValue(resultDir);
    q.addBindValue(resultDir);
    q.addBindValue(QDateTime::currentDateTimeUtc().toString(Qt::ISODate));
    q.addBindValue(taskId);
    if (q.exec()) return true;
    if (error) *error = q.lastError().text();
    return false;
}

qint64 DatabaseManager::addModel(qint64 trainTaskId, const QVariantMap &m, QString *error)
{
    QSqlQuery q(m_db);
    q.prepare("INSERT OR REPLACE INTO model(train_task_id,name,format,precision_type,path,source_model_path,input_size,file_size,created_at) VALUES(?,?,?,?,?,?,?,?,?)");
    q.addBindValue(trainTaskId > 0 ? QVariant(trainTaskId) : QVariant());
    q.addBindValue(m.value("name"));
    q.addBindValue(m.value("format"));
    q.addBindValue(m.value("precision"));
    q.addBindValue(m.value("path"));
    q.addBindValue(m.value("sourcePath"));
    q.addBindValue(m.value("inputSize"));
    q.addBindValue(m.value("fileSize"));
    q.addBindValue(QDateTime::currentDateTimeUtc().toString(Qt::ISODate));
    if (!q.exec()) {
        if (error) *error = q.lastError().text();
        return -1;
    }
    return q.lastInsertId().toLongLong();
}

qint64 DatabaseManager::upsertDataset(const QString &name, const QString &rootDir, QString *error)
{
    QSqlQuery find(m_db);
    find.prepare("SELECT id FROM dataset WHERE root_dir=? ORDER BY id DESC LIMIT 1");
    find.addBindValue(rootDir);
    if (find.exec() && find.next()) return find.value(0).toLongLong();
    QSqlQuery q(m_db);
    q.prepare("INSERT INTO dataset(name,root_dir,created_at) VALUES(?,?,?)");
    q.addBindValue(name);
    q.addBindValue(rootDir);
    q.addBindValue(QDateTime::currentDateTimeUtc().toString(Qt::ISODate));
    if (!q.exec()) {
        if (error) *error = q.lastError().text();
        return -1;
    }
    return q.lastInsertId().toLongLong();
}

qint64 DatabaseManager::upsertImage(qint64 datasetId, const QString &path, int width, int height,
                                    QString *error)
{
    QSqlQuery q(m_db);
    q.prepare("INSERT INTO image(dataset_id,path,width,height) VALUES(?,?,?,?) "
              "ON CONFLICT(path) DO UPDATE SET dataset_id=excluded.dataset_id,width=excluded.width,height=excluded.height");
    q.addBindValue(datasetId); q.addBindValue(path); q.addBindValue(width); q.addBindValue(height);
    if (!q.exec()) {
        if (error) *error = q.lastError().text();
        return -1;
    }
    QSqlQuery find(m_db); find.prepare("SELECT id FROM image WHERE path=?"); find.addBindValue(path);
    return find.exec() && find.next() ? find.value(0).toLongLong() : -1;
}

bool DatabaseManager::replaceAnnotations(qint64 imageId, const QVector<QVariantMap> &items,
                                         QString *error)
{
    if (!m_db.transaction()) return false;
    QSqlQuery remove(m_db); remove.prepare("DELETE FROM annotation WHERE image_id=?");
    remove.addBindValue(imageId);
    if (!remove.exec()) { m_db.rollback(); if (error) *error = remove.lastError().text(); return false; }
    for (const auto &item : items) {
        QSqlQuery classQuery(m_db);
        classQuery.prepare("SELECT id FROM class_info WHERE class_index=?");
        classQuery.addBindValue(item.value("classId"));
        if (!classQuery.exec() || !classQuery.next()) continue;
        QSqlQuery insert(m_db);
        insert.prepare("INSERT INTO annotation(image_id,class_id,x,y,w,h,created_at) VALUES(?,?,?,?,?,?,?)");
        insert.addBindValue(imageId); insert.addBindValue(classQuery.value(0));
        insert.addBindValue(item.value("x")); insert.addBindValue(item.value("y"));
        insert.addBindValue(item.value("w")); insert.addBindValue(item.value("h"));
        insert.addBindValue(QDateTime::currentDateTimeUtc().toString(Qt::ISODate));
        if (!insert.exec()) { m_db.rollback(); if (error) *error = insert.lastError().text(); return false; }
    }
    return m_db.commit();
}
