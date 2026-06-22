#include "../src/database/databasemanager.h"
#include "../src/dataset/datasetmanager.h"
#include "../src/utils/runtimepaths.h"
#include "../src/process/processmanager.h"

#include <QFile>
#include <QTemporaryDir>
#include <QSqlQuery>
#include <QtTest>

class CoreTests : public QObject
{
    Q_OBJECT
private Q_SLOTS:
    void yoloRoundTrip()
    {
        QTemporaryDir dir;
        const QString path = dir.filePath("label.txt");
        QVector<YoloAnnotation> expected{{2, QRectF(.1,.2,.3,.4)}};
        QString error;
        QVERIFY2(DatasetManager::writeYolo(path, expected, &error), qPrintable(error));
        QVector<YoloAnnotation> actual;
        QVERIFY2(DatasetManager::readYolo(path, &actual, &error), qPrintable(error));
        QCOMPARE(actual.size(), 1);
        QCOMPARE(actual[0].classId, 2);
        QVERIFY(qAbs(actual[0].normalizedRect.x() - .1) < 1e-5);
    }

    void databaseMigration()
    {
        QTemporaryDir dir;
        DatabaseManager db(dir.filePath("test.db"));
        QString error;
        QVERIFY2(db.initialize(&error), qPrintable(error));
        QSqlQuery query(db.database());
        QVERIFY(query.exec("SELECT COUNT(*) FROM class_info"));
        QVERIFY(query.next());
        QCOMPARE(query.value(0).toInt(), 1);
    }

    void runtimePathsFindRootFromBuildDirectories()
    {
        QTemporaryDir dir;
        QDir root(dir.path());
        QVERIFY(root.mkpath("python"));
        QVERIFY(root.mkpath("build/subdir"));
        QFile project(root.filePath("pyproject.toml"));
        QVERIFY(project.open(QIODevice::WriteOnly));
        project.write("[project]\nname='test'\n");
        project.close();
        const RuntimePaths paths = RuntimePaths::fromExecutable(root.filePath("build/subdir"));
        QCOMPARE(QDir::cleanPath(paths.projectRoot()), QDir::cleanPath(root.absolutePath()));
        QCOMPARE(QDir::cleanPath(paths.scriptPath("quantize_onnx.py")),
                 QDir::cleanPath(root.filePath("python/quantize_onnx.py")));
    }

    void trainingAndModelRecords()
    {
        QTemporaryDir dir;
        DatabaseManager db(dir.filePath("records.db"));
        QString error;
        QVERIFY2(db.initialize(&error), qPrintable(error));
        const qint64 task = db.createTrainTask("dataset.yaml", "{}", "train.log", &error);
        QVERIFY(task > 0);
        QVERIFY(db.finishTrainTask(task, "completed", {{"map50", .8}}, &error));
        const qint64 model = db.addModel(task, {{"name","best.pt"},{"format","pt"},
            {"precision","fp32"},{"path",dir.filePath("best.pt")},{"fileSize",42}}, &error);
        QVERIFY(model > 0);
    }

    void parsesStructuredProcessResult()
    {
        ProcessManager manager;
        QSignalSpy resultSpy(&manager, &ProcessManager::structuredResult);
        QSignalSpy finishedSpy(&manager, &ProcessManager::finished);
#ifdef Q_OS_WIN
        manager.start("test", "powershell.exe",
                      {"-NoProfile", "-Command",
                       "Write-Output 'QTYOLO_RESULT={\"status\":\"completed\",\"value\":7}'"},
                      QDir::currentPath());
#else
        manager.start("test", "/bin/sh",
                      {"-c", "printf '%s\n' 'QTYOLO_RESULT={\"status\":\"completed\",\"value\":7}'"},
                      QDir::currentPath());
#endif
        QVERIFY(finishedSpy.wait(5000));
        QCOMPARE(resultSpy.size(), 1);
        const QJsonObject result = resultSpy.takeFirst().at(0).toJsonObject();
        QCOMPARE(result.value("status").toString(), QString("completed"));
        QCOMPARE(result.value("value").toInt(), 7);
    }
};

QTEST_MAIN(CoreTests)
#include "test_core.moc"
