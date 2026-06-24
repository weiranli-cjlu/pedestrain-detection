#pragma once

#include "annotation/annotationview.h"
#include "database/databasemanager.h"
#include "infer/onnxdetector.h"
#include "process/processmanager.h"
#include "utils/runtimepaths.h"

#include <QMainWindow>

class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QListWidget;
class QLineEdit;
class QPlainTextEdit;
class QProgressBar;
class QSpinBox;
class QStackedWidget;
class QTableWidget;
class QPushButton;
class ImagePreview;

class MainWindow : public QMainWindow
{
    Q_OBJECT
public:
    explicit MainWindow(QWidget *parent = nullptr);

private:
    QWidget *createDatasetPage();
    QWidget *createAnnotationPage();
    QWidget *createTrainPage();
    QWidget *createQuantizePage();
    QWidget *createInferPage();
    QWidget *createHistoryPage();
    QWidget *pathRow(const QString &label, QLineEdit **edit, bool directory = false,
                     const QString &filter = {});
    void appendLog(const QString &text);
    void refreshClasses();
    void refreshHistory();
    bool validatePythonTask(const QString &script, const QStringList &requiredPaths,
                            QString *error) const;
    QProcessEnvironment pythonEnvironment() const;
    QStringList classNames() const;
    void saveCurrentAnnotationsToDatabase();
    void handleTrainResult(const QJsonObject &result);
    void refreshTrainResultImages(const QString &resultDir);
    void handleModelResult(const QJsonObject &result);
    void handlePythonInferenceResult(const QJsonObject &result);
    void runCppInference(const QImage &image);
    bool showAndPersistInferenceResult(const QString &imagePath, const QString &resultPath,
                                       const QString &modelPath, const QString &backend,
                                       double elapsedMs, const QVector<QVariantMap> &detections,
                                       QString *error);
    void openImageViewer(const QString &title, const QImage &image);
    void openTrainResult(qint64 taskId);
    void restoreInferenceResult(qint64 taskId);

    RuntimePaths m_paths;
    DatabaseManager m_database;
    ProcessManager m_trainProcess;
    ProcessManager m_quantizeProcess;
    ProcessManager m_inferProcess;
    OnnxDetector m_detector;

    QListWidget *m_navigation = nullptr;
    QStackedWidget *m_pages = nullptr;
    QPlainTextEdit *m_log = nullptr;
    QProgressBar *m_busy = nullptr;

    QLineEdit *m_sourceDir = nullptr;
    QListWidget *m_images = nullptr;
    QListWidget *m_classes = nullptr;
    QDoubleSpinBox *m_trainRatio = nullptr;
    QSpinBox *m_seed = nullptr;
    QLineEdit *m_exportDir = nullptr;

    AnnotationView *m_annotation = nullptr;
    QListWidget *m_annotationImages = nullptr;
    QComboBox *m_annotationClass = nullptr;

    QLineEdit *m_yamlPath = nullptr;
    QComboBox *m_modelPreset = nullptr;
    QLineEdit *m_customModelPath = nullptr;
    QSpinBox *m_epochs = nullptr;
    QSpinBox *m_batch = nullptr;
    QSpinBox *m_imageSize = nullptr;
    QComboBox *m_device = nullptr;
    ImagePreview *m_normalizedConfusionPreview = nullptr;
    ImagePreview *m_f1CurvePreview = nullptr;
    ImagePreview *m_prCurvePreview = nullptr;

    QLineEdit *m_ptPath = nullptr;
    QLineEdit *m_onnxPath = nullptr;
    QLineEdit *m_calibrationDir = nullptr;
    QComboBox *m_quantizationType = nullptr;

    QLineEdit *m_inferModel = nullptr;
    QLineEdit *m_inferImage = nullptr;
    QComboBox *m_inferBackend = nullptr;
    QLabel *m_inferDescription = nullptr;
    ImagePreview *m_originalPreview = nullptr;
    ImagePreview *m_resultPreview = nullptr;
    QTableWidget *m_resultTable = nullptr;
    QDoubleSpinBox *m_confidence = nullptr;
    QDoubleSpinBox *m_nms = nullptr;
    QPushButton *m_inferButton = nullptr;
    bool m_pythonInferenceResultReceived = false;

    QTableWidget *m_history = nullptr;
    QTableWidget *m_trainHistory = nullptr;
    QTableWidget *m_modelHistory = nullptr;
    qint64 m_currentDatasetId = -1;
    qint64 m_currentTrainTaskId = -1;
    QString m_currentTrainResultDir;
    QString m_currentTrainLogPath;
    QString m_trainLogBuffer;
};
