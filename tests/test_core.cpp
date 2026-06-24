#include "../src/database/databasemanager.h"
#include "../src/dataset/datasetmanager.h"
#include "../src/utils/runtimepaths.h"
#include "../src/process/processmanager.h"
#include "../src/infer/onnxdetector.h"
#include "../src/widgets/imagepreview.h"
#include "../src/annotation/annotationview.h"

#include <QFile>
#include <QGraphicsRectItem>
#include <QGraphicsSimpleTextItem>
#include <QTemporaryDir>
#include <QUuid>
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

    void databaseMigrationAddsTrainingResultDirectory()
    {
        QTemporaryDir dir;
        const QString path = dir.filePath("legacy.db");
        const QString connectionName = "legacy-" + QUuid::createUuid().toString();
        {
            QSqlDatabase legacy = QSqlDatabase::addDatabase("QSQLITE", connectionName);
            legacy.setDatabaseName(path);
            QVERIFY(legacy.open());
            QSqlQuery query(legacy);
            QVERIFY(query.exec(
                "CREATE TABLE train_task(id INTEGER PRIMARY KEY, dataset_id INTEGER,"
                "status TEXT NOT NULL,parameters_json TEXT,log_path TEXT,precision REAL,"
                "recall REAL,map50 REAL,map5095 REAL,started_at TEXT,finished_at TEXT)"));
            legacy.close();
        }
        QSqlDatabase::removeDatabase(connectionName);

        DatabaseManager db(path);
        QString error;
        QVERIFY2(db.initialize(&error), qPrintable(error));
        QSqlQuery columns(db.database());
        QVERIFY(columns.exec("PRAGMA table_info(train_task)"));
        bool hasResultDir = false;
        while (columns.next())
            hasResultDir = hasResultDir || columns.value(1).toString() == "result_dir";
        QVERIFY(hasResultDir);
    }

    void databaseMigrationAddsInferenceBackend()
    {
        QTemporaryDir dir;
        const QString path = dir.filePath("legacy.db");
        const QString connectionName = "legacy-infer-" + QUuid::createUuid().toString();
        {
            QSqlDatabase legacy = QSqlDatabase::addDatabase("QSQLITE", connectionName);
            legacy.setDatabaseName(path);
            QVERIFY(legacy.open());
            QSqlQuery query(legacy);
            QVERIFY(query.exec(
                "CREATE TABLE inference_task(id INTEGER PRIMARY KEY,image_path TEXT NOT NULL,"
                "result_path TEXT,model_path TEXT NOT NULL,elapsed_ms REAL,created_at TEXT NOT NULL)"));
            legacy.close();
        }
        QSqlDatabase::removeDatabase(connectionName);

        DatabaseManager db(path);
        QString error;
        QVERIFY2(db.initialize(&error), qPrintable(error));
        QSqlQuery columns(db.database());
        QVERIFY(columns.exec("PRAGMA table_info(inference_task)"));
        bool hasBackend = false;
        while (columns.next())
            hasBackend = hasBackend || columns.value(1).toString() == "backend";
        QVERIFY(hasBackend);

        const qint64 task = db.createInferenceTask(
            "image.jpg", "result.jpg", "model.pt", "python", 12.5, &error);
        QVERIFY2(task > 0, qPrintable(error));
        QSqlQuery record(db.database());
        record.prepare("SELECT backend,elapsed_ms FROM inference_task WHERE id=?");
        record.addBindValue(task);
        QVERIFY(record.exec());
        QVERIFY(record.next());
        QCOMPARE(record.value(0).toString(), QString("python"));
        QCOMPARE(record.value(1).toDouble(), 12.5);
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
        const QString resultDir = dir.filePath("runs/train_1");
        const qint64 task = db.createTrainTask(
            "dataset.yaml", "{}", "train.log", resultDir, &error);
        QVERIFY(task > 0);
        QVERIFY(db.finishTrainTask(task, "completed", {{"map50", .8}}, resultDir, &error));
        const qint64 model = db.addModel(task, {{"name","best.pt"},{"format","pt"},
            {"precision","fp32"},{"path",dir.filePath("best.pt")},{"fileSize",42}}, &error);
        QVERIFY(model > 0);
        QSqlQuery record(db.database());
        record.prepare("SELECT result_dir,log_path FROM train_task WHERE id=?");
        record.addBindValue(task);
        QVERIFY(record.exec());
        QVERIFY(record.next());
        QCOMPARE(record.value(0).toString(), resultDir);
        QCOMPARE(record.value(1).toString(), QString("train.log"));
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

    void inferenceClassNamesPreferModelMetadata()
    {
        QTemporaryDir dir;
        const QString modelPath = dir.filePath("animals.onnx");
        QFile metadata(modelPath + ".json");
        QVERIFY(metadata.open(QIODevice::WriteOnly));
        metadata.write(R"({"input_size":640,"names":{"0":"猫","1":"狗"}})");
        metadata.close();

        OnnxDetector detector;
        detector.setClassNames({"object"});
        QString error;
        QVERIFY(!detector.load(modelPath, &error));
        QCOMPARE(detector.className(0), QString("猫"));
        QCOMPARE(detector.className(1), QString("狗"));
        QCOMPARE(detector.className(2), QString("class_2"));
    }

    void inferenceClassNamesFallBackAndResetBetweenModels()
    {
        QTemporaryDir dir;
        const QString firstModel = dir.filePath("first.onnx");
        QFile metadata(firstModel + ".json");
        QVERIFY(metadata.open(QIODevice::WriteOnly));
        metadata.write(R"({"names":{"0":"猫","1":"狗"}})");
        metadata.close();

        OnnxDetector detector;
        detector.setClassNames({"行人", "自行车"});
        QString error;
        QVERIFY(!detector.load(firstModel, &error));
        QCOMPARE(detector.className(0), QString("猫"));

        const QString secondModel = dir.filePath("second.onnx");
        QFile invalidMetadata(secondModel + ".json");
        QVERIFY(invalidMetadata.open(QIODevice::WriteOnly));
        invalidMetadata.write(R"({"names":{"0":"汽车","2":"卡车"}})");
        invalidMetadata.close();

        error.clear();
        QVERIFY(!detector.load(secondModel, &error));
        QCOMPARE(detector.className(0), QString("行人"));
        QCOMPARE(detector.className(1), QString("自行车"));
        QCOMPARE(detector.className(2), QString("class_2"));

        error.clear();
        QVERIFY(!detector.load(dir.filePath("third.onnx"), &error));
        QCOMPARE(detector.className(0), QString("行人"));
        QCOMPARE(detector.className(1), QString("自行车"));
    }

    void imagePreviewKeepsAspectRatioWhenResized()
    {
        ImagePreview preview("空");
        preview.resize(400, 300);
        preview.show();
        QImage image(800, 400, QImage::Format_RGB32);
        image.fill(Qt::red);
        preview.setImage(image);
        QCoreApplication::processEvents();

        QVERIFY(!preview.pixmap().isNull());
        QCOMPARE(preview.pixmap().width() * image.height(),
                 preview.pixmap().height() * image.width());
        QVERIFY(preview.pixmap().size().width() <= preview.contentsRect().width());
        QVERIFY(preview.pixmap().size().height() <= preview.contentsRect().height());

        const QSize firstSize = preview.pixmap().size();
        preview.resize(280, 280);
        QCoreApplication::processEvents();
        QVERIFY(preview.pixmap().size() != firstSize);
        QCOMPARE(preview.pixmap().width() * image.height(),
                 preview.pixmap().height() * image.width());
    }

    void imagePreviewActivatesOnlyWithAnImage()
    {
        ImagePreview preview("空");
        preview.resize(300, 200);
        preview.show();
        QSignalSpy activated(&preview, &ImagePreview::activated);

        QTest::mouseDClick(&preview, Qt::LeftButton);
        QCOMPARE(activated.size(), 0);

        QImage image(100, 100, QImage::Format_RGB32);
        image.fill(Qt::blue);
        preview.setImage(image);
        QTest::mouseDClick(&preview, Qt::LeftButton);
        QCOMPARE(activated.size(), 1);
        QCOMPARE(preview.image(), image);
    }

    void imagePreviewUpdatesEmptyState()
    {
        ImagePreview preview("初始提示");
        preview.resize(300, 200);
        preview.show();
        QCOMPARE(preview.text(), QString("初始提示"));

        preview.setPlaceholder("训练进行中");
        QCOMPARE(preview.text(), QString("训练进行中"));

        QImage image(100, 100, QImage::Format_RGB32);
        image.fill(Qt::green);
        preview.setImage(image);
        QVERIFY(!preview.pixmap().isNull());

        preview.setPlaceholder("结果图片缺失");
        QVERIFY(!preview.pixmap().isNull());
        preview.setImage({});
        QCOMPARE(preview.text(), QString("结果图片缺失"));
    }

    void annotationLabelsAndExplicitClassChange()
    {
        QTemporaryDir dir;
        const QString imagePath = dir.filePath("sample.png");
        QImage image(200, 100, QImage::Format_RGB32);
        image.fill(Qt::black);
        QVERIFY(image.save(imagePath));

        QString error;
        QVERIFY(DatasetManager::writeYolo(
            dir.filePath("sample.txt"), {{0, QRectF(.1, .1, .4, .5)}}, &error));

        AnnotationView view;
        view.setClassNames({"行人", "自行车"});
        QVERIFY2(view.loadImage(imagePath, &error), qPrintable(error));

        QGraphicsRectItem *box = nullptr;
        QGraphicsSimpleTextItem *label = nullptr;
        for (QGraphicsItem *item : view.scene()->items()) {
            if (!box) box = dynamic_cast<QGraphicsRectItem *>(item);
            if (!label) label = dynamic_cast<QGraphicsSimpleTextItem *>(item);
        }
        QVERIFY(box);
        QVERIFY(label);
        QCOMPARE(label->text(), QString("0 · 行人"));

        box->setSelected(true);
        view.setCurrentClass(1);
        QCOMPARE(view.annotations().constFirst().classId, 0);

        QCOMPARE(view.setSelectedClass(1), 1);
        QCOMPARE(view.annotations().constFirst().classId, 1);
        QCOMPARE(label->text(), QString("1 · 自行车"));
        QCOMPARE(view.boxCount(), 1);

        view.setClassNames({"行人"});
        QCOMPARE(label->text(), QString("1 · class_1"));

        QVERIFY2(view.save(&error), qPrintable(error));
        AnnotationView reloaded;
        reloaded.setClassNames({"行人", "自行车"});
        QVERIFY2(reloaded.loadImage(imagePath, &error), qPrintable(error));
        QCOMPARE(reloaded.annotations().constFirst().classId, 1);
    }

    void annotationUndoRedoAndHistoryReset()
    {
        QTemporaryDir dir;
        const QString firstPath = dir.filePath("first.png");
        const QString secondPath = dir.filePath("second.png");
        QImage image(200, 100, QImage::Format_RGB32);
        image.fill(Qt::black);
        QVERIFY(image.save(firstPath));
        QVERIFY(image.save(secondPath));

        QString error;
        QVERIFY(DatasetManager::writeYolo(
            dir.filePath("first.txt"), {{0, QRectF(.1, .1, .4, .5)}}, &error));

        AnnotationView view;
        view.setClassNames({"行人", "自行车"});
        QVERIFY2(view.loadImage(firstPath, &error), qPrintable(error));
        QVERIFY(!view.canUndo());
        QVERIFY(!view.canRedo());

        QSignalSpy changed(&view, &AnnotationView::annotationChanged);
        QSignalSpy undoAvailability(&view, &AnnotationView::canUndoChanged);
        QSignalSpy redoAvailability(&view, &AnnotationView::canRedoChanged);

        auto boxes = view.scene()->items();
        QGraphicsRectItem *box = nullptr;
        for (QGraphicsItem *item : boxes)
            if ((box = dynamic_cast<QGraphicsRectItem *>(item))) break;
        QVERIFY(box);
        box->setSelected(true);
        QCOMPARE(view.setSelectedClass(1), 1);
        QVERIFY(view.canUndo());
        QVERIFY(!view.canRedo());
        QCOMPARE(view.annotations().constFirst().classId, 1);

        view.undo();
        QCOMPARE(view.annotations().constFirst().classId, 0);
        QVERIFY(!view.canUndo());
        QVERIFY(view.canRedo());

        view.redo();
        QCOMPARE(view.annotations().constFirst().classId, 1);
        QVERIFY(view.canUndo());
        QVERIFY(!view.canRedo());

        view.undo();
        box = nullptr;
        for (QGraphicsItem *item : view.scene()->items())
            if ((box = dynamic_cast<QGraphicsRectItem *>(item))) break;
        QVERIFY(box);
        box->setSelected(true);
        view.deleteSelected();
        QCOMPARE(view.boxCount(), 0);
        QVERIFY(!view.canRedo());
        view.undo();
        QCOMPARE(view.boxCount(), 1);

        QVERIFY2(view.loadImage(secondPath, &error), qPrintable(error));
        QCOMPARE(view.boxCount(), 0);
        QVERIFY(!view.canUndo());
        QVERIFY(!view.canRedo());
        QVERIFY(changed.size() >= 5);
        QVERIFY(!undoAvailability.isEmpty());
        QVERIFY(!redoAvailability.isEmpty());
    }

    void annotationDrawingMoveAndResizeAreUndoable()
    {
        QTemporaryDir dir;
        const QString imagePath = dir.filePath("sample.png");
        QImage image(240, 160, QImage::Format_RGB32);
        image.fill(Qt::black);
        QVERIFY(image.save(imagePath));

        AnnotationView view;
        view.resize(600, 400);
        view.show();
        QString error;
        QVERIFY2(view.loadImage(imagePath, &error), qPrintable(error));
        QCoreApplication::processEvents();

        const QPoint drawStart = view.mapFromScene(QPointF(30, 30));
        const QPoint drawEnd = view.mapFromScene(QPointF(110, 100));
        QTest::mousePress(view.viewport(), Qt::LeftButton, Qt::NoModifier, drawStart);
        QTest::mouseMove(view.viewport(), drawEnd, 20);
        QTest::mouseRelease(view.viewport(), Qt::LeftButton, Qt::NoModifier, drawEnd);
        QCOMPARE(view.boxCount(), 1);
        QVERIFY(view.canUndo());
        view.undo();
        QCOMPARE(view.boxCount(), 0);
        view.redo();
        QCOMPARE(view.boxCount(), 1);

        QGraphicsRectItem *box = nullptr;
        for (QGraphicsItem *item : view.scene()->items())
            if ((box = dynamic_cast<QGraphicsRectItem *>(item))) break;
        QVERIFY(box);
        const QRectF beforeMove = view.annotations().constFirst().normalizedRect;
        const QPoint moveStart = view.mapFromScene(box->sceneBoundingRect().center());
        const QPoint moveEnd = view.mapFromScene(box->sceneBoundingRect().center() + QPointF(20, 10));
        QTest::mousePress(view.viewport(), Qt::LeftButton, Qt::NoModifier, moveStart);
        QTest::mouseMove(view.viewport(), moveEnd, 20);
        QTest::mouseRelease(view.viewport(), Qt::LeftButton, Qt::NoModifier, moveEnd);
        const QRectF afterMove = view.annotations().constFirst().normalizedRect;
        QVERIFY(afterMove.topLeft() != beforeMove.topLeft());
        view.undo();
        QCOMPARE(view.annotations().constFirst().normalizedRect, beforeMove);
        view.redo();
        QCOMPARE(view.annotations().constFirst().normalizedRect, afterMove);

        box = nullptr;
        for (QGraphicsItem *item : view.scene()->items())
            if ((box = dynamic_cast<QGraphicsRectItem *>(item))) break;
        QVERIFY(box);
        const QRectF beforeResize = view.annotations().constFirst().normalizedRect;
        const QPointF resizeCorner = box->mapToScene(box->rect().bottomRight());
        const QPoint resizeStart = view.mapFromScene(resizeCorner);
        const QPoint resizeEnd = view.mapFromScene(
            resizeCorner + QPointF(15, 10));
        QTest::mousePress(view.viewport(), Qt::LeftButton, Qt::NoModifier, resizeStart);
        QTest::mouseMove(view.viewport(), resizeEnd, 20);
        QTest::mouseRelease(view.viewport(), Qt::LeftButton, Qt::NoModifier, resizeEnd);
        const QRectF afterResize = view.annotations().constFirst().normalizedRect;
        QVERIFY(afterResize.size() != beforeResize.size());
        view.undo();
        QCOMPARE(view.annotations().constFirst().normalizedRect, beforeResize);
        view.redo();
        QCOMPARE(view.annotations().constFirst().normalizedRect, afterResize);
    }
};

QTEST_MAIN(CoreTests)
#include "test_core.moc"
