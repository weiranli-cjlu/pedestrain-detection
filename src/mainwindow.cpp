#include "mainwindow.h"

#include "dataset/datasetmanager.h"
#include "widgets/imagepreview.h"

#include <QComboBox>
#include <QDateTime>
#include <QDesktopServices>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFile>
#include <QFileInfo>
#include <QFrame>
#include <QFormLayout>
#include <QGroupBox>
#include <QHeaderView>
#include <QGridLayout>
#include <QInputDialog>
#include <QElapsedTimer>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QScrollArea>
#include <QScreen>
#include <QShortcut>
#include <QSpinBox>
#include <QStatusBar>
#include <QSplitter>
#include <QSqlError>
#include <QSqlQuery>
#include <QStackedWidget>
#include <QStandardPaths>
#include <QTableWidget>
#include <QTabWidget>
#include <QToolBar>
#include <QUrl>
#include <QVBoxLayout>

namespace {
QPushButton *button(const QString &text, const char *style = nullptr)
{
    auto *b = new QPushButton(text);
    if (style) b->setProperty("kind", style);
    return b;
}

QString fileSizeMb(qint64 bytes)
{
    return bytes > 0 ? QString::number(bytes / (1024.0 * 1024.0), 'f', 2) + " MB" : "-";
}

void configureHistoryTable(QTableWidget *table)
{
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table->setSelectionBehavior(QAbstractItemView::SelectRows);
    table->setSelectionMode(QAbstractItemView::SingleSelection);
    table->setWordWrap(false);
    table->setTextElideMode(Qt::ElideNone);
    table->setHorizontalScrollMode(QAbstractItemView::ScrollPerPixel);
    table->horizontalHeader()->setMinimumSectionSize(72);
    table->horizontalHeader()->setSectionResizeMode(QHeaderView::Interactive);
}

QTableWidgetItem *pathItem(const QString &path)
{
    auto *item = new QTableWidgetItem(path.isEmpty() ? "-" : QFileInfo(path).fileName());
    item->setToolTip(path);
    return item;
}
}

MainWindow::MainWindow(QWidget *parent) : QMainWindow(parent), m_paths(RuntimePaths::discover())
{
    setWindowTitle("Qt YOLO 图像标注、训练与推理系统");
    resize(1440, 900);
    setMinimumSize(1100, 700);

    QString error;
    if (!m_database.initialize(&error))
        QMessageBox::critical(this, "数据库初始化失败", error);

    auto *central = new QWidget;
    auto *root = new QVBoxLayout(central);
    root->setContentsMargins(0, 0, 0, 0);
    root->setSpacing(0);
    auto *body = new QSplitter;
    m_navigation = new QListWidget;
    m_navigation->setObjectName("navigation");
    m_navigation->setFixedWidth(190);
    m_navigation->addItems({"▣  数据集管理", "▧  图像标注", "▶  模型训练",
                            "◇  导出与量化", "◎  图像推理", "≡  历史记录"});
    m_navigation->setCurrentRow(0);
    m_pages = new QStackedWidget;
    m_pages->addWidget(createDatasetPage());
    m_pages->addWidget(createAnnotationPage());
    m_pages->addWidget(createTrainPage());
    m_pages->addWidget(createQuantizePage());
    m_pages->addWidget(createInferPage());
    m_pages->addWidget(createHistoryPage());
    body->addWidget(m_navigation);
    body->addWidget(m_pages);
    body->setStretchFactor(1, 1);
    root->addWidget(body, 1);

    auto *logPanel = new QWidget;
    auto *logLayout = new QVBoxLayout(logPanel);
    logLayout->setContentsMargins(12, 4, 12, 8);
    auto *logHeader = new QHBoxLayout;
    logHeader->addWidget(new QLabel("系统日志"));
    m_busy = new QProgressBar;
    m_busy->setMaximumWidth(180);
    m_busy->setRange(0, 1);
    m_busy->setValue(1);
    logHeader->addStretch();
    logHeader->addWidget(m_busy);
    logLayout->addLayout(logHeader);
    m_log = new QPlainTextEdit;
    m_log->setReadOnly(true);
    m_log->setMaximumHeight(125);
    logLayout->addWidget(m_log);
    root->addWidget(logPanel);
    setCentralWidget(central);

    setStyleSheet(R"(
        QMainWindow,QWidget { background:#10131a; color:#e8edf5; font:14px "Microsoft YaHei UI"; }
        #navigation { background:#171b25; border:0; padding:16px 8px; font-size:15px; }
        #navigation::item { padding:14px 12px; margin:3px; border-radius:7px; }
        #navigation::item:selected { background:#176b87; color:white; }
        QGroupBox { border:1px solid #303746; border-radius:8px; margin-top:12px; padding:14px; font-weight:600; }
        QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 6px; }
        QPushButton { background:#253044; border:1px solid #3a465a; border-radius:6px; padding:7px 14px; }
        QPushButton:hover { background:#34435c; }
        QPushButton[kind="primary"] { background:#147c9e; border-color:#2ac6ef; }
        QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox,QPlainTextEdit,QListWidget,QTableWidget {
            background:#181d27; border:1px solid #343c4b; border-radius:5px; padding:5px;
        }
        QHeaderView::section { background:#222938; padding:7px; border:0; }
        QProgressBar { border:1px solid #343c4b; border-radius:4px; text-align:center; }
        QProgressBar::chunk { background:#2ac6ef; }
    )");

    connect(m_navigation, &QListWidget::currentRowChanged, m_pages, &QStackedWidget::setCurrentIndex);
    connect(m_navigation, &QListWidget::currentRowChanged, this, [this](int row) {
        if (row == 5) refreshHistory();
    });
    auto connectProcess = [this](ProcessManager &process, const QString &name) {
        connect(&process, &ProcessManager::output, this, &MainWindow::appendLog);
        connect(&process, &ProcessManager::started, this, [this, name] {
            m_busy->setRange(0, 0); appendLog(name + "已启动");
        });
        connect(&process, &ProcessManager::finished, this, [this, name](bool ok, int code) {
            m_busy->setRange(0, 1); m_busy->setValue(1);
            appendLog(QString("%1%2（退出码 %3）").arg(name, ok ? "完成" : "失败").arg(code));
        });
    };
    connectProcess(m_trainProcess, "训练任务");
    connectProcess(m_quantizeProcess, "模型处理");
    connectProcess(m_inferProcess, "Python 推理");
    connect(&m_trainProcess, &ProcessManager::structuredResult,
            this, &MainWindow::handleTrainResult);
    connect(&m_quantizeProcess, &ProcessManager::structuredResult,
            this, &MainWindow::handleModelResult);
    connect(&m_inferProcess, &ProcessManager::structuredResult,
            this, &MainWindow::handlePythonInferenceResult);
    connect(&m_inferProcess, &ProcessManager::started, this, [this] {
        m_inferButton->setEnabled(false);
    });
    connect(&m_inferProcess, &ProcessManager::finished, this, [this](bool ok, int) {
        m_inferButton->setEnabled(true);
        if (!ok && !m_pythonInferenceResultReceived)
            QMessageBox::warning(this, "Python 推理失败", "推理进程执行失败，请查看系统日志。");
    });
    connect(&m_trainProcess, &ProcessManager::finished, this, [this](bool ok, int) {
        QFile log(m_currentTrainLogPath);
        if (log.open(QIODevice::WriteOnly | QIODevice::Text))
            log.write(m_trainLogBuffer.toUtf8());
        if (!ok && m_currentTrainTaskId > 0) {
            QString error;
            m_database.finishTrainTask(
                m_currentTrainTaskId, "failed", {}, m_currentTrainResultDir, &error);
            for (ImagePreview *preview : {
                     m_normalizedConfusionPreview, m_f1CurvePreview, m_prCurvePreview}) {
                preview->setPlaceholder("训练未成功完成，无可用图表");
                preview->setImage({});
            }
        }
    });
    connect(&m_trainProcess, &ProcessManager::output, this, [this](const QString &text) {
        m_trainLogBuffer += text;
    });
    refreshClasses();
    appendLog("应用已就绪 · 数据库：" + m_database.path());
    appendLog("可执行文件：" + m_paths.executablePath());
    appendLog("项目根目录：" + m_paths.projectRoot());
    appendLog("uv：" + m_paths.uvProgram());
    appendLog("OpenCV DNN：已启用");
}

QWidget *MainWindow::pathRow(const QString &labelText, QLineEdit **edit, bool directory, const QString &filter)
{
    auto *w = new QWidget;
    auto *layout = new QHBoxLayout(w);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(new QLabel(labelText));
    *edit = new QLineEdit;
    layout->addWidget(*edit, 1);
    auto *browse = button("浏览…");
    layout->addWidget(browse);
    connect(browse, &QPushButton::clicked, this, [this, edit, directory, filter] {
        const QString value = directory
            ? QFileDialog::getExistingDirectory(this, "选择目录", (*edit)->text())
            : QFileDialog::getOpenFileName(this, "选择文件", (*edit)->text(), filter);
        if (!value.isEmpty()) (*edit)->setText(value);
    });
    return w;
}

QWidget *MainWindow::createDatasetPage()
{
    auto *page = new QWidget;
    auto *layout = new QVBoxLayout(page);
    auto *title = new QLabel("<h2>数据集管理</h2><span style='color:#94a0b5'>导入图片、管理类别并生成标准 YOLO 数据集</span>");
    layout->addWidget(title);
    layout->addWidget(pathRow("图片目录", &m_sourceDir, true));
    auto *actions = new QHBoxLayout;
    auto *scan = button("扫描图片", "primary");
    auto *addClass = button("新增类别");
    auto *renameClass = button("重命名");
    auto *deleteClass = button("删除类别");
    actions->addWidget(scan); actions->addStretch();
    actions->addWidget(addClass); actions->addWidget(renameClass); actions->addWidget(deleteClass);
    layout->addLayout(actions);
    auto *split = new QSplitter;
    m_images = new QListWidget;
    m_images->setViewMode(QListView::IconMode);
    m_images->setIconSize(QSize(120, 90));
    m_images->setResizeMode(QListView::Adjust);
    m_classes = new QListWidget;
    split->addWidget(m_images); split->addWidget(m_classes);
    split->setStretchFactor(0, 4); split->setStretchFactor(1, 1);
    layout->addWidget(split, 1);
    auto *exportGroup = new QGroupBox("训练集 / 验证集导出");
    auto *exportLayout = new QHBoxLayout(exportGroup);
    m_trainRatio = new QDoubleSpinBox; m_trainRatio->setRange(.1, .95); m_trainRatio->setValue(.8); m_trainRatio->setSingleStep(.05);
    m_seed = new QSpinBox; m_seed->setRange(0, 999999); m_seed->setValue(42);
    m_exportDir = new QLineEdit(QDir(m_paths.dataDir()).filePath("yolo_dataset"));
    auto *chooseExport = button("选择目录");
    auto *doExport = button("生成数据集", "primary");
    exportLayout->addWidget(new QLabel("训练比例")); exportLayout->addWidget(m_trainRatio);
    exportLayout->addWidget(new QLabel("随机种子")); exportLayout->addWidget(m_seed);
    exportLayout->addWidget(m_exportDir, 1); exportLayout->addWidget(chooseExport); exportLayout->addWidget(doExport);
    layout->addWidget(exportGroup);

    connect(scan, &QPushButton::clicked, this, [this] {
        m_images->clear(); m_annotationImages->clear();
        const QStringList paths = DatasetManager::scanImages(m_sourceDir->text());
        QString databaseError;
        m_currentDatasetId = m_database.upsertDataset(
            QFileInfo(m_sourceDir->text()).fileName(), m_sourceDir->text(), &databaseError);
        for (const QString &path : paths) {
            const QImage image(path);
            m_database.upsertImage(m_currentDatasetId, path, image.width(), image.height(), &databaseError);
            auto *item = new QListWidgetItem(QIcon(path), QFileInfo(path).fileName());
            item->setData(Qt::UserRole, path);
            m_images->addItem(item);
            auto *annotationItem = new QListWidgetItem(QFileInfo(path).fileName());
            annotationItem->setData(Qt::UserRole, path);
            m_annotationImages->addItem(annotationItem);
        }
        appendLog(QString("已扫描 %1 张图片").arg(paths.size()));
    });
    connect(addClass, &QPushButton::clicked, this, [this] {
        bool ok = false; const QString name = QInputDialog::getText(this, "新增类别", "类别名称", QLineEdit::Normal, {}, &ok).trimmed();
        if (!ok || name.isEmpty()) return;
        QSqlQuery q(m_database.database());
        q.prepare("INSERT INTO class_info(name,class_index) SELECT ?,COALESCE(MAX(class_index),-1)+1 FROM class_info");
        q.addBindValue(name);
        if (!q.exec()) QMessageBox::warning(this, "新增失败", q.lastError().text());
        refreshClasses();
    });
    connect(renameClass, &QPushButton::clicked, this, [this] {
        if (!m_classes->currentItem()) return;
        bool ok = false; const QString name = QInputDialog::getText(this, "重命名类别", "新名称", QLineEdit::Normal, m_classes->currentItem()->text(), &ok).trimmed();
        if (!ok || name.isEmpty()) return;
        QSqlQuery q(m_database.database()); q.prepare("UPDATE class_info SET name=? WHERE id=?");
        q.addBindValue(name); q.addBindValue(m_classes->currentItem()->data(Qt::UserRole));
        if (!q.exec()) QMessageBox::warning(this, "重命名失败", q.lastError().text());
        refreshClasses();
    });
    connect(deleteClass, &QPushButton::clicked, this, [this] {
        if (!m_classes->currentItem()) return;
        QSqlQuery used(m_database.database()); used.prepare("SELECT COUNT(*) FROM annotation WHERE class_id=?");
        used.addBindValue(m_classes->currentItem()->data(Qt::UserRole)); used.exec(); used.next();
        if (used.value(0).toInt() > 0) { QMessageBox::warning(this, "无法删除", "该类别仍被标注引用。"); return; }
        QSqlQuery q(m_database.database()); q.prepare("DELETE FROM class_info WHERE id=?");
        q.addBindValue(m_classes->currentItem()->data(Qt::UserRole)); q.exec(); refreshClasses();
    });
    connect(chooseExport, &QPushButton::clicked, this, [this] {
        const QString p = QFileDialog::getExistingDirectory(this, "导出目录", m_exportDir->text());
        if (!p.isEmpty()) m_exportDir->setText(p);
    });
    connect(doExport, &QPushButton::clicked, this, [this] {
        QStringList images, classes;
        for (int i=0;i<m_images->count();++i) images << m_images->item(i)->data(Qt::UserRole).toString();
        QSqlQuery q(m_database.database()); q.exec("SELECT name FROM class_info ORDER BY class_index");
        while(q.next()) classes << q.value(0).toString();
        QString yaml, error;
        if (!DatasetManager::exportDataset(images, classes, m_exportDir->text(), m_trainRatio->value(), m_seed->value(), &yaml, &error)) {
            QMessageBox::warning(this, "导出失败", error); return;
        }
        m_yamlPath->setText(yaml); appendLog("数据集已生成：" + yaml);
    });
    return page;
}

QWidget *MainWindow::createAnnotationPage()
{
    auto *page = new QWidget; auto *layout = new QVBoxLayout(page);
    layout->addWidget(new QLabel("<h2>图像标注</h2>"));
    auto *tools = new QHBoxLayout;
    m_annotationClass = new QComboBox;
    auto *changeClass = button("修改选中类别");
    auto *undo = button("撤销"), *redo = button("重做");
    auto *save = button("保存标注", "primary"), *remove = button("删除选中"), *fit = button("适应窗口"), *left = button("↶ 旋转"), *right = button("↷ 旋转");
    undo->setShortcut(QKeySequence::Undo);
    redo->setShortcut(QKeySequence::Redo);
    auto *alternateRedo = new QShortcut(QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_Z), page);
    undo->setEnabled(false);
    redo->setEnabled(false);
    tools->addWidget(new QLabel("当前类别")); tools->addWidget(m_annotationClass);
    tools->addWidget(changeClass); tools->addWidget(undo); tools->addWidget(redo); tools->addWidget(save); tools->addWidget(remove); tools->addWidget(fit); tools->addWidget(left); tools->addWidget(right); tools->addStretch();
    layout->addLayout(tools);
    auto *split = new QSplitter;
    m_annotationImages = new QListWidget;
    m_annotation = new AnnotationView;
    split->addWidget(m_annotationImages); split->addWidget(m_annotation);
    split->setStretchFactor(1, 1); m_annotationImages->setMaximumWidth(240);
    layout->addWidget(split, 1);
    connect(m_annotationImages, &QListWidget::currentItemChanged, this, [this](QListWidgetItem *current) {
        if (!current) return; QString error;
        if (!m_annotation->imagePath().isEmpty()) saveCurrentAnnotationsToDatabase();
        if (!m_annotation->loadImage(current->data(Qt::UserRole).toString(), &error)) QMessageBox::warning(this, "加载失败", error);
    });
    connect(m_annotationClass, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int index) {
        if (index >= 0) m_annotation->setCurrentClass(m_annotationClass->itemData(index).toInt());
    });
    connect(changeClass, &QPushButton::clicked, this, [this] {
        const int index = m_annotationClass->currentIndex();
        if (index < 0) return;
        const int selected = m_annotation->setSelectedClass(m_annotationClass->itemData(index).toInt());
        if (selected == 0)
            statusBar()->showMessage("请先选择需要修改类别的标注框", 3000);
        else
            statusBar()->showMessage(QString("已为 %1 个标注框设置类别").arg(selected), 3000);
    });
    connect(save, &QPushButton::clicked, this, [this] {
        QString e;
        if (!m_annotation->save(&e)) QMessageBox::warning(this,"保存失败",e);
        else { saveCurrentAnnotationsToDatabase(); appendLog("标注已保存并同步到数据库"); }
    });
    connect(remove, &QPushButton::clicked, m_annotation, &AnnotationView::deleteSelected);
    connect(undo, &QPushButton::clicked, m_annotation, &AnnotationView::undo);
    connect(redo, &QPushButton::clicked, m_annotation, &AnnotationView::redo);
    connect(alternateRedo, &QShortcut::activated, m_annotation, &AnnotationView::redo);
    connect(m_annotation, &AnnotationView::canUndoChanged, undo, &QPushButton::setEnabled);
    connect(m_annotation, &AnnotationView::canRedoChanged, redo, &QPushButton::setEnabled);
    connect(fit, &QPushButton::clicked, m_annotation, &AnnotationView::fitImage);
    connect(left, &QPushButton::clicked, this, [this]{ m_annotation->rotateImage(-90); });
    connect(right, &QPushButton::clicked, this, [this]{ m_annotation->rotateImage(90); });
    connect(m_annotation, &AnnotationView::statusMessage, this, [this](const QString &message) {
        statusBar()->showMessage(message);
    });
    return page;
}

QWidget *MainWindow::createTrainPage()
{
    auto *page = new QWidget;
    auto *pageLayout = new QVBoxLayout(page);
    pageLayout->setContentsMargins(0, 0, 0, 0);
    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    auto *content = new QWidget;
    auto *layout = new QVBoxLayout(content);
    layout->addWidget(new QLabel("<h2>YOLO 模型训练</h2><span style='color:#94a0b5'>Qt 使用 QProcess 调用 uv 管理的 Python 环境</span>"));
    layout->addWidget(pathRow("dataset.yaml", &m_yamlPath, false, "YAML (*.yaml *.yml)"));
    auto *formGroup = new QGroupBox("训练参数"); auto *form = new QFormLayout(formGroup);
    m_modelPreset = new QComboBox; m_modelPreset->addItems({"yolov8n.pt","yolo11n.pt","自定义模型"});
    m_customModelPath = new QLineEdit; m_customModelPath->setEnabled(false);
    auto *customRow = new QWidget; auto *customLayout = new QHBoxLayout(customRow);
    customLayout->setContentsMargins(0,0,0,0); customLayout->addWidget(m_customModelPath);
    auto *customBrowse = button("浏览…"); customLayout->addWidget(customBrowse);
    m_epochs = new QSpinBox; m_epochs->setRange(1,10000); m_epochs->setValue(100);
    m_batch = new QSpinBox; m_batch->setRange(1,512); m_batch->setValue(16);
    m_imageSize = new QSpinBox; m_imageSize->setRange(128,2048); m_imageSize->setSingleStep(32); m_imageSize->setValue(640);
    m_device = new QComboBox; m_device->addItems({"cpu","0"});
    form->addRow("基础模型",m_modelPreset); form->addRow("自定义模型",customRow);
    form->addRow("Epochs",m_epochs); form->addRow("Batch",m_batch); form->addRow("输入尺寸",m_imageSize); form->addRow("设备",m_device);
    layout->addWidget(formGroup);
    auto *buttons = new QHBoxLayout; auto *start=button("开始训练","primary"), *stop=button("停止训练");
    buttons->addStretch(); buttons->addWidget(start); buttons->addWidget(stop); layout->addLayout(buttons);

    auto *resultsGroup = new QGroupBox("训练结果");
    auto *resultsGrid = new QGridLayout(resultsGroup);
    const auto addResultPreview = [this, resultsGrid](
                                      const QString &title, ImagePreview **target,
                                      int row, int column) {
        auto *container = new QWidget;
        auto *containerLayout = new QVBoxLayout(container);
        containerLayout->setContentsMargins(0, 0, 0, 0);
        containerLayout->addWidget(new QLabel(title));
        *target = new ImagePreview("训练完成后显示");
        (*target)->setMinimumHeight(260);
        containerLayout->addWidget(*target);
        resultsGrid->addWidget(container, row, column);
        connect(*target, &ImagePreview::activated, this, [this, target, title] {
            openImageViewer(title, (*target)->image());
        });
    };
    addResultPreview("归一化混淆矩阵", &m_normalizedConfusionPreview, 0, 0);
    addResultPreview("F1 曲线", &m_f1CurvePreview, 0, 1);
    addResultPreview("PR 曲线", &m_prCurvePreview, 1, 0);
    resultsGrid->setColumnStretch(0, 1);
    resultsGrid->setColumnStretch(1, 1);
    layout->addWidget(resultsGroup);
    layout->addStretch();
    scroll->setWidget(content);
    pageLayout->addWidget(scroll);

    connect(m_modelPreset, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int index) {
        m_customModelPath->setEnabled(index == m_modelPreset->count() - 1);
    });
    connect(customBrowse, &QPushButton::clicked, this, [this] {
        const QString path = QFileDialog::getOpenFileName(this, "选择基础模型", {}, "PyTorch (*.pt)");
        if (!path.isEmpty()) m_customModelPath->setText(path);
    });
    connect(start,&QPushButton::clicked,this,[this]{
        const QString model = m_modelPreset->currentIndex() == m_modelPreset->count() - 1
            ? m_customModelPath->text() : m_modelPreset->currentText();
        QString validationError;
        QStringList required{m_yamlPath->text()};
        if (m_modelPreset->currentIndex() == m_modelPreset->count() - 1) required << model;
        if (!validatePythonTask("train_yolo.py", required, &validationError)) {
            QMessageBox::warning(this, "无法开始训练", validationError); return;
        }
        QDir().mkpath(m_paths.runsDir());
        m_trainLogBuffer.clear();
        const QString runName = "train_" + QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss_zzz");
        m_currentTrainResultDir = QDir(m_paths.runsDir()).filePath(runName);
        QDir().mkpath(m_currentTrainResultDir);
        m_currentTrainLogPath = QDir(m_currentTrainResultDir).filePath("train.log");
        const QStringList args={"run","python",m_paths.scriptPath("train_yolo.py"),"--data",m_yamlPath->text(),"--model",model,
            "--epochs",QString::number(m_epochs->value()),"--batch",QString::number(m_batch->value()),"--imgsz",QString::number(m_imageSize->value()),
            "--device",m_device->currentText(),"--project",m_paths.runsDir(),"--name",runName};
        const QJsonObject parameters{{"data",m_yamlPath->text()},{"model",model},{"epochs",m_epochs->value()},
            {"batch",m_batch->value()},{"imgsz",m_imageSize->value()},{"device",m_device->currentText()}};
        QString databaseError;
        m_currentTrainTaskId = m_database.createTrainTask(
            m_yamlPath->text(), QString::fromUtf8(QJsonDocument(parameters).toJson(QJsonDocument::Compact)),
            m_currentTrainLogPath, m_currentTrainResultDir, &databaseError);
        if (m_currentTrainTaskId < 0) {
            QMessageBox::warning(this, "训练记录创建失败", databaseError);
            return;
        }
        for (ImagePreview *preview : {
                 m_normalizedConfusionPreview, m_f1CurvePreview, m_prCurvePreview}) {
            preview->setPlaceholder("训练进行中，完成后显示");
            preview->setImage({});
        }
        m_trainProcess.start("YOLO 训练",m_paths.uvProgram(),args,m_paths.projectRoot(),pythonEnvironment());
    });
    connect(stop,&QPushButton::clicked,&m_trainProcess,&ProcessManager::stop);
    return page;
}

QWidget *MainWindow::createQuantizePage()
{
    auto *page=new QWidget; auto *layout=new QVBoxLayout(page);
    layout->addWidget(new QLabel("<h2>ONNX 导出与模型量化</h2>"));
    layout->addWidget(pathRow("PyTorch 模型",&m_ptPath,false,"PyTorch (*.pt)"));
    layout->addWidget(pathRow("FP32 ONNX",&m_onnxPath,false,"ONNX (*.onnx)"));
    layout->addWidget(pathRow("校准图片目录",&m_calibrationDir,true));
    auto *quantizationRow = new QHBoxLayout;
    quantizationRow->addWidget(new QLabel("量化类别"));
    m_quantizationType = new QComboBox;
    m_quantizationType->addItem("INT8 (S8/S8)", "int8");
    m_quantizationType->addItem("UINT8 (U8/S8)", "uint8");
    quantizationRow->addWidget(m_quantizationType);
    quantizationRow->addStretch();
    layout->addLayout(quantizationRow);
    auto *buttons=new QHBoxLayout; auto *exportButton=button("导出 ONNX","primary"), *quantizeButton=button("静态量化"), *validate=button("验证模型");
    buttons->addWidget(exportButton); buttons->addWidget(quantizeButton); buttons->addWidget(validate); buttons->addStretch(); layout->addLayout(buttons); layout->addStretch();
    connect(exportButton,&QPushButton::clicked,this,[this]{
        QString error;
        if (!validatePythonTask("export_onnx.py", {m_ptPath->text()}, &error)) { QMessageBox::warning(this,"无法导出",error); return; }
        m_quantizeProcess.start("导出 ONNX",m_paths.uvProgram(),{"run","python",m_paths.scriptPath("export_onnx.py"),"--model",m_ptPath->text(),"--imgsz",QString::number(m_imageSize->value())},m_paths.projectRoot(),pythonEnvironment());
    });
    connect(quantizeButton,&QPushButton::clicked,this,[this]{
        QString error;
        if (!validatePythonTask("quantize_onnx.py", {m_onnxPath->text(),m_calibrationDir->text()}, &error)) { QMessageBox::warning(this,"无法量化",error); return; }
        const QString quantType = m_quantizationType->currentData().toString();
        m_quantizeProcess.start(quantType.toUpper()+" 量化",m_paths.uvProgram(),{"run","python",m_paths.scriptPath("quantize_onnx.py"),"--model",m_onnxPath->text(),"--calibration",m_calibrationDir->text(),"--quant-type",quantType},m_paths.projectRoot(),pythonEnvironment());
    });
    connect(validate,&QPushButton::clicked,this,[this]{
        QString error;
        if (!validatePythonTask("validate_onnx.py", {m_onnxPath->text()}, &error)) { QMessageBox::warning(this,"无法验证",error); return; }
        m_quantizeProcess.start("验证 ONNX",m_paths.uvProgram(),{"run","python",m_paths.scriptPath("validate_onnx.py"),"--model",m_onnxPath->text()},m_paths.projectRoot(),pythonEnvironment());
    });
    return page;
}

QWidget *MainWindow::createInferPage()
{
    auto *page=new QWidget; auto *layout=new QVBoxLayout(page);
    m_inferDescription = new QLabel;
    layout->addWidget(m_inferDescription);
    auto *backendRow = new QHBoxLayout;
    backendRow->addWidget(new QLabel("推理后端"));
    m_inferBackend = new QComboBox;
    m_inferBackend->addItem("C++ · OpenCV DNN", "cpp");
    m_inferBackend->addItem("Python · Ultralytics", "python");
    backendRow->addWidget(m_inferBackend);
    backendRow->addStretch();
    layout->addLayout(backendRow);
    auto *modelRow = new QWidget;
    auto *modelLayout = new QHBoxLayout(modelRow);
    modelLayout->setContentsMargins(0, 0, 0, 0);
    modelLayout->addWidget(new QLabel("推理模型"));
    m_inferModel = new QLineEdit;
    modelLayout->addWidget(m_inferModel, 1);
    auto *modelBrowse = button("浏览…");
    modelLayout->addWidget(modelBrowse);
    layout->addWidget(modelRow);
    layout->addWidget(pathRow("待检测图片",&m_inferImage,false,"Images (*.jpg *.jpeg *.png *.bmp)"));
    auto *settings=new QHBoxLayout; m_confidence=new QDoubleSpinBox; m_confidence->setRange(.01,.99); m_confidence->setValue(.25); m_confidence->setSingleStep(.05);
    m_nms=new QDoubleSpinBox; m_nms->setRange(.01,.99); m_nms->setValue(.45); m_nms->setSingleStep(.05);
    m_inferButton=button("开始推理","primary");
    settings->addWidget(new QLabel("置信度")); settings->addWidget(m_confidence); settings->addWidget(new QLabel("NMS")); settings->addWidget(m_nms); settings->addWidget(m_inferButton); settings->addStretch(); layout->addLayout(settings);
    auto *previews=new QSplitter; m_originalPreview=new ImagePreview("原始图像 · 双击查看大图"); m_resultPreview=new ImagePreview("检测结果 · 双击查看大图");
    previews->addWidget(m_originalPreview); previews->addWidget(m_resultPreview);
    previews->setStretchFactor(0,1); previews->setStretchFactor(1,2); previews->setSizes({360,720});
    m_resultTable=new QTableWidget(0,7); m_resultTable->setHorizontalHeaderLabels({"类别","置信度","x","y","w","h","模型"}); m_resultTable->horizontalHeader()->setStretchLastSection(true);
    auto *content=new QSplitter(Qt::Vertical); content->addWidget(previews); content->addWidget(m_resultTable);
    content->setStretchFactor(0,4); content->setStretchFactor(1,1); content->setSizes({620,180});
    layout->addWidget(content,1);
    connect(m_originalPreview,&ImagePreview::activated,this,[this]{
        openImageViewer("原始图像",m_originalPreview->image());
    });
    connect(m_resultPreview,&ImagePreview::activated,this,[this]{
        openImageViewer("检测结果",m_resultPreview->image());
    });
    auto updateBackendUi = [this] {
        const bool python = m_inferBackend->currentData().toString() == "python";
        m_inferDescription->setText(python
            ? "<h2>Python 图像推理</h2><span style='color:#94a0b5'>Ultralytics 在 CPU 上加载 PT 或 ONNX，异步执行推理</span>"
            : "<h2>C++ 图像推理</h2><span style='color:#94a0b5'>OpenCV DNN 加载 ONNX，执行预处理、NMS 与结果持久化</span>");
    };
    connect(m_inferBackend, qOverload<int>(&QComboBox::currentIndexChanged),
            this, [updateBackendUi](int) { updateBackendUi(); });
    connect(modelBrowse, &QPushButton::clicked, this, [this] {
        const bool python = m_inferBackend->currentData().toString() == "python";
        const QString filter = python
            ? "YOLO 模型 (*.pt *.onnx)"
            : "ONNX 模型 (*.onnx)";
        const QString path = QFileDialog::getOpenFileName(
            this, "选择推理模型", m_inferModel->text(), filter);
        if (!path.isEmpty()) m_inferModel->setText(path);
    });
    updateBackendUi();
    connect(m_inferButton,&QPushButton::clicked,this,[this]{
        QString error; QImage image(m_inferImage->text());
        if(image.isNull()){ QMessageBox::warning(this,"图片无效","请选择可读取的图片"); return; }
        m_originalPreview->setImage(image);
        m_resultPreview->setImage({});
        const QString backend = m_inferBackend->currentData().toString();
        const QString suffix = QFileInfo(m_inferModel->text()).suffix().toLower();
        if (backend == "cpp") {
            if (suffix != "onnx") {
                QMessageBox::warning(this, "模型格式不支持", "C++ 推理仅支持 ONNX 模型。");
                return;
            }
            runCppInference(image);
            return;
        }
        if (suffix != "pt" && suffix != "onnx") {
            QMessageBox::warning(this, "模型格式不支持", "Python 推理仅支持 PT 和 ONNX 模型。");
            return;
        }
        if (!validatePythonTask("infer_yolo.py",
                                {m_inferModel->text(), m_inferImage->text()}, &error)) {
            QMessageBox::warning(this, "无法开始推理", error);
            return;
        }
        const QString resultDir=m_paths.resultsDir();
        QDir().mkpath(resultDir);
        const QString resultPath=QDir(resultDir).filePath(
            QFileInfo(m_inferImage->text()).completeBaseName()+"_python_"+
            QDateTime::currentDateTime().toString("yyyyMMdd_hhmmss_zzz")+".jpg");
        m_pythonInferenceResultReceived = false;
        m_inferProcess.start("Python YOLO 推理", m_paths.uvProgram(),
            {"run","python",m_paths.scriptPath("infer_yolo.py"),
             "--model",m_inferModel->text(),"--image",m_inferImage->text(),
             "--confidence",QString::number(m_confidence->value()),
             "--nms",QString::number(m_nms->value()),"--output",resultPath},
            m_paths.projectRoot(),pythonEnvironment());
    });
    return page;
}

void MainWindow::runCppInference(const QImage &image)
{
    QString error;
    m_detector.setClassNames(classNames());
    if (!m_detector.load(m_inferModel->text(), &error)) {
        QMessageBox::warning(this, "模型加载失败", error);
        return;
    }
    QElapsedTimer timer;
    timer.start();
    QImage rendered;
    const auto result = m_detector.detect(
        image, m_confidence->value(), m_nms->value(), &rendered, &error);
    const double elapsedMs = timer.nsecsElapsed() / 1000000.0;
    if (!error.isEmpty()) {
        QMessageBox::warning(this, "推理失败", error);
        return;
    }
    const QString resultDir=m_paths.resultsDir();
    QDir().mkpath(resultDir);
    const QString resultPath=QDir(resultDir).filePath(
        QFileInfo(m_inferImage->text()).completeBaseName()+"_cpp_"+
        QDateTime::currentDateTime().toString("yyyyMMdd_hhmmss_zzz")+".jpg");
    if (!rendered.save(resultPath)) {
        QMessageBox::warning(this, "结果保存失败", resultPath);
        return;
    }
    QVector<QVariantMap> detections;
    for (const auto &d : result)
        detections.append({{"classId",d.classId},{"className",d.className},
            {"confidence",d.confidence},{"x",d.box.x()},{"y",d.box.y()},
            {"w",d.box.width()},{"h",d.box.height()}});
    if (!showAndPersistInferenceResult(m_inferImage->text(), resultPath,
            m_inferModel->text(), "cpp", elapsedMs, detections, &error))
        QMessageBox::warning(this, "结果保存失败", error);
}

void MainWindow::handlePythonInferenceResult(const QJsonObject &result)
{
    m_pythonInferenceResultReceived = true;
    if (result.value("status").toString() != "completed") {
        QMessageBox::warning(this, "Python 推理失败", "脚本返回了无效状态。");
        return;
    }
    QVector<QVariantMap> detections;
    for (const QJsonValue &value : result.value("detections").toArray()) {
        const QJsonObject item = value.toObject();
        detections.append({
            {"classId",item.value("class_id").toInt(-1)},
            {"className",item.value("class_name").toString()},
            {"confidence",item.value("confidence").toDouble()},
            {"x",item.value("x").toInt()},{"y",item.value("y").toInt()},
            {"w",item.value("w").toInt()},{"h",item.value("h").toInt()}
        });
    }
    QString error;
    if (!showAndPersistInferenceResult(
            result.value("image_path").toString(),
            result.value("result_path").toString(),
            result.value("model_path").toString(),
            "python", result.value("elapsed_ms").toDouble(),
            detections, &error))
        QMessageBox::warning(this, "Python 结果处理失败", error);
}

bool MainWindow::showAndPersistInferenceResult(
    const QString &imagePath, const QString &resultPath, const QString &modelPath,
    const QString &backend, double elapsedMs, const QVector<QVariantMap> &detections,
    QString *error)
{
    const QImage rendered(resultPath);
    if (rendered.isNull()) {
        if (error) *error = "无法读取结果图片：" + resultPath;
        return false;
    }
    const qint64 task = m_database.createInferenceTask(
        imagePath, resultPath, modelPath, backend, elapsedMs, error);
    if (task < 0) return false;
    for (const QVariantMap &d : detections) {
        if (!m_database.addDetection(task, d, error))
            return false;
    }
    m_resultPreview->setImage(rendered);
    m_resultTable->setRowCount(0);
    for (const QVariantMap &d : detections) {
        const int row=m_resultTable->rowCount();
        m_resultTable->insertRow(row);
        const QStringList values={
            d.value("className").toString(),
            QString::number(d.value("confidence").toDouble(),'f',3),
            d.value("x").toString(),d.value("y").toString(),
            d.value("w").toString(),d.value("h").toString(),
            QFileInfo(modelPath).fileName()
        };
        for(int c=0;c<values.size();++c)
            m_resultTable->setItem(row,c,new QTableWidgetItem(values[c]));
    }
    appendLog(QString("%1 推理完成：%2 个检测结果，耗时 %3 ms，已保存 %4")
        .arg(backend == "python" ? "Python" : "C++")
        .arg(detections.size()).arg(elapsedMs, 0, 'f', 2).arg(resultPath));
    return true;
}

void MainWindow::openImageViewer(const QString &title, const QImage &image)
{
    if (image.isNull()) return;

    auto *dialog = new QDialog(this);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    dialog->setWindowTitle(title);
    auto *layout = new QVBoxLayout(dialog);
    auto *preview = new ImagePreview(title);
    preview->setCursor(Qt::ArrowCursor);
    preview->setToolTip("图片将随窗口大小等比例缩放");
    preview->setImage(image);
    layout->addWidget(preview);

    const QRect available = screen()->availableGeometry();
    dialog->resize(qRound(available.width() * .8), qRound(available.height() * .8));
    dialog->show();
}

QWidget *MainWindow::createHistoryPage()
{
    auto *page=new QWidget; auto *layout=new QVBoxLayout(page);
    auto *bar=new QHBoxLayout; bar->addWidget(new QLabel("<h2>训练、模型与推理历史</h2>")); bar->addStretch(); auto *refresh=button("刷新"); bar->addWidget(refresh); layout->addLayout(bar);
    auto *tabs = new QTabWidget;
    m_history=new QTableWidget(0,8); m_history->setHorizontalHeaderLabels({"时间","后端","图片","模型","结果图片","检测数","ID","操作"}); layout->addWidget(m_history);
    m_trainHistory=new QTableWidget(0,8); m_trainHistory->setHorizontalHeaderLabels({"开始时间","状态","Precision","Recall","mAP50","mAP50-95","ID","操作"});
    m_modelHistory=new QTableWidget(0,7); m_modelHistory->setHorizontalHeaderLabels({"时间","名称","格式","精度","路径","大小","ID"});
    for (QTableWidget *table : {m_trainHistory, m_modelHistory, m_history})
        configureHistoryTable(table);
    tabs->addTab(m_trainHistory,"训练记录"); tabs->addTab(m_modelHistory,"模型记录"); tabs->addTab(m_history,"推理记录");
    layout->removeWidget(m_history);
    layout->addWidget(tabs);
    connect(refresh,&QPushButton::clicked,this,&MainWindow::refreshHistory); return page;
}

void MainWindow::appendLog(const QString &text)
{
    m_log->appendPlainText(QDateTime::currentDateTime().toString("[hh:mm:ss] ") + text.trimmed());
}

void MainWindow::refreshClasses()
{
    if(!m_classes || !m_annotationClass)return;
    m_classes->clear(); m_annotationClass->clear();
    QStringList names;
    QSqlQuery q(m_database.database()); q.exec("SELECT id,name,class_index FROM class_info ORDER BY class_index");
    while(q.next()){ auto *item=new QListWidgetItem(QString("%1  %2").arg(q.value(2).toInt()).arg(q.value(1).toString())); item->setData(Qt::UserRole,q.value(0)); m_classes->addItem(item);
        m_annotationClass->addItem(QString("%1 · %2").arg(q.value(2).toInt()).arg(q.value(1).toString()),q.value(2));
        while (names.size() <= q.value(2).toInt()) names.append(QString());
        names[q.value(2).toInt()] = q.value(1).toString();
    }
    m_annotation->setClassNames(names);
}

void MainWindow::refreshHistory()
{
    m_history->setRowCount(0);
    QSqlQuery inference(m_database.database());
    inference.exec("SELECT t.created_at,t.backend,t.image_path,t.model_path,t.result_path,"
                   "COUNT(d.id),t.id FROM inference_task t LEFT JOIN detection d ON d.task_id=t.id "
                   "GROUP BY t.id ORDER BY t.id DESC");
    while (inference.next()) {
        const int row = m_history->rowCount();
        m_history->insertRow(row);
        m_history->setItem(row, 0, new QTableWidgetItem(inference.value(0).toString()));
        m_history->setItem(row, 1, new QTableWidgetItem(
            inference.value(1).toString() == "python" ? "Python" : "C++"));
        m_history->setItem(row, 2, pathItem(inference.value(2).toString()));
        m_history->setItem(row, 3, pathItem(inference.value(3).toString()));
        m_history->setItem(row, 4, pathItem(inference.value(4).toString()));
        m_history->setItem(row, 5, new QTableWidgetItem(inference.value(5).toString()));
        const qint64 taskId = inference.value(6).toLongLong();
        m_history->setItem(row, 6, new QTableWidgetItem(QString::number(taskId)));
        auto *view = button("查看");
        connect(view, &QPushButton::clicked, this, [this, taskId] { restoreInferenceResult(taskId); });
        m_history->setCellWidget(row, 7, view);
    }

    m_trainHistory->setRowCount(0);
    QSqlQuery training(m_database.database());
    training.exec("SELECT started_at,status,precision,recall,map50,map5095,id FROM train_task ORDER BY id DESC");
    while (training.next()) {
        const int row = m_trainHistory->rowCount();
        m_trainHistory->insertRow(row);
        for (int column = 0; column < 7; ++column)
            m_trainHistory->setItem(row, column, new QTableWidgetItem(training.value(column).toString()));
        const qint64 taskId = training.value(6).toLongLong();
        auto *view = button("查看");
        connect(view, &QPushButton::clicked, this, [this, taskId] { openTrainResult(taskId); });
        m_trainHistory->setCellWidget(row, 7, view);
    }

    m_modelHistory->setRowCount(0);
    QSqlQuery models(m_database.database());
    models.exec("SELECT created_at,name,format,precision_type,path,file_size,id FROM model ORDER BY id DESC");
    while (models.next()) {
        const int row = m_modelHistory->rowCount();
        m_modelHistory->insertRow(row);
        m_modelHistory->setItem(row, 0, new QTableWidgetItem(models.value(0).toString()));
        auto *name = new QTableWidgetItem(models.value(1).toString());
        name->setToolTip(models.value(4).toString());
        m_modelHistory->setItem(row, 1, name);
        m_modelHistory->setItem(row, 2, new QTableWidgetItem(models.value(2).toString()));
        m_modelHistory->setItem(row, 3, new QTableWidgetItem(models.value(3).toString()));
        m_modelHistory->setItem(row, 4, pathItem(models.value(4).toString()));
        m_modelHistory->setItem(row, 5, new QTableWidgetItem(fileSizeMb(models.value(5).toLongLong())));
        m_modelHistory->setItem(row, 6, new QTableWidgetItem(models.value(6).toString()));
    }

    for (QTableWidget *table : {m_trainHistory, m_modelHistory, m_history}) {
        table->resizeColumnsToContents();
        table->horizontalHeader()->setSectionResizeMode(0, QHeaderView::ResizeToContents);
    }
    m_trainHistory->horizontalHeader()->setSectionResizeMode(7, QHeaderView::ResizeToContents);
    m_history->horizontalHeader()->setSectionResizeMode(7, QHeaderView::ResizeToContents);
    m_modelHistory->horizontalHeader()->setSectionResizeMode(4, QHeaderView::Stretch);
}

void MainWindow::openTrainResult(qint64 taskId)
{
    QSqlQuery query(m_database.database());
    query.prepare("SELECT result_dir FROM train_task WHERE id=?");
    query.addBindValue(taskId);
    if (!query.exec() || !query.next()) {
        QMessageBox::warning(this, "无法查看", "找不到对应的训练记录。");
        return;
    }

    QString resultDir = query.value(0).toString();
    if (resultDir.isEmpty()) {
        QSqlQuery model(m_database.database());
        model.prepare("SELECT path FROM model WHERE train_task_id=? ORDER BY id LIMIT 1");
        model.addBindValue(taskId);
        if (model.exec() && model.next())
            resultDir = QFileInfo(model.value(0).toString()).absoluteDir().absolutePath() + "/..";
    }
    resultDir = QDir::cleanPath(resultDir);
    if (resultDir.isEmpty() || !QDir(resultDir).exists()) {
        QMessageBox::warning(this, "训练结果不存在", "无法定位该次训练的结果目录。");
        return;
    }

    const QStringList candidates = {
        "results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
        "BoxPR_curve.png", "BoxP_curve.png", "BoxR_curve.png", "BoxF1_curve.png",
        "val_batch0_pred.jpg"
    };
    auto *dialog = new QDialog(this);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    dialog->setWindowTitle(QString("训练结果 · #%1").arg(taskId));
    auto *layout = new QVBoxLayout(dialog);
    auto *bar = new QHBoxLayout;
    auto *directoryLabel = new QLabel(resultDir);
    directoryLabel->setTextInteractionFlags(Qt::TextSelectableByMouse);
    auto *openDirectory = button("打开结果目录");
    bar->addWidget(directoryLabel, 1);
    bar->addWidget(openDirectory);
    layout->addLayout(bar);
    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    auto *content = new QWidget;
    auto *grid = new QGridLayout(content);
    int imageCount = 0;
    for (const QString &name : candidates) {
        const QString path = QDir(resultDir).filePath(name);
        QImage image(path);
        if (image.isNull()) continue;
        auto *group = new QGroupBox(name);
        auto *groupLayout = new QVBoxLayout(group);
        auto *preview = new ImagePreview("无法加载图片");
        preview->setMinimumHeight(240);
        preview->setImage(image);
        groupLayout->addWidget(preview);
        connect(preview, &ImagePreview::activated, this,
                [this, name, image] { openImageViewer(name, image); });
        grid->addWidget(group, imageCount / 2, imageCount % 2);
        ++imageCount;
    }
    if (imageCount == 0)
        grid->addWidget(new QLabel("结果目录中没有找到可展示的常用图表。"), 0, 0);
    scroll->setWidget(content);
    layout->addWidget(scroll);
    connect(openDirectory, &QPushButton::clicked, this, [resultDir] {
        QDesktopServices::openUrl(QUrl::fromLocalFile(resultDir));
    });
    const QRect available = screen()->availableGeometry();
    dialog->resize(qRound(available.width() * .85), qRound(available.height() * .85));
    dialog->show();
}

void MainWindow::restoreInferenceResult(qint64 taskId)
{
    QSqlQuery task(m_database.database());
    task.prepare("SELECT image_path,result_path,model_path,backend FROM inference_task WHERE id=?");
    task.addBindValue(taskId);
    if (!task.exec() || !task.next()) {
        QMessageBox::warning(this, "无法查看", "找不到对应的推理记录。");
        return;
    }

    const QString imagePath = task.value(0).toString();
    const QString resultPath = task.value(1).toString();
    const QString modelPath = task.value(2).toString();
    const QString backend = task.value(3).toString();
    const QImage original(imagePath);
    const QImage result(resultPath);
    if (original.isNull() || result.isNull()) {
        QStringList missing;
        if (original.isNull()) missing << "原始图片：" + imagePath;
        if (result.isNull()) missing << "结果图片：" + resultPath;
        QMessageBox::warning(this, "结果文件缺失", missing.join("\n"));
        return;
    }

    m_inferImage->setText(imagePath);
    m_inferModel->setText(modelPath);
    const int backendIndex = m_inferBackend->findData(
        backend == "python" ? "python" : "cpp");
    if (backendIndex >= 0) m_inferBackend->setCurrentIndex(backendIndex);
    m_originalPreview->setImage(original);
    m_resultPreview->setImage(result);
    m_resultTable->setRowCount(0);
    QSqlQuery detections(m_database.database());
    detections.prepare("SELECT class_name,confidence,x,y,w,h FROM detection WHERE task_id=? ORDER BY id");
    detections.addBindValue(taskId);
    if (detections.exec()) {
        while (detections.next()) {
            const int row = m_resultTable->rowCount();
            m_resultTable->insertRow(row);
            for (int column = 0; column < 6; ++column)
                m_resultTable->setItem(row, column,
                    new QTableWidgetItem(column == 1
                        ? QString::number(detections.value(column).toDouble(), 'f', 3)
                        : detections.value(column).toString()));
            m_resultTable->setItem(row, 6, new QTableWidgetItem(QFileInfo(modelPath).fileName()));
        }
    }
    m_navigation->setCurrentRow(4);
    appendLog(QString("已恢复推理记录 #%1").arg(taskId));
}

bool MainWindow::validatePythonTask(const QString &script, const QStringList &requiredPaths,
                                    QString *error) const
{
    if (!m_paths.hasPythonResources() || !QFileInfo::exists(m_paths.scriptPath(script))) {
        if (error) *error = "无法定位 Python 资源目录。\n项目根目录：" + m_paths.projectRoot()
            + "\n脚本：" + m_paths.scriptPath(script);
        return false;
    }
    if (m_paths.uvProgram() == "uv" && QStandardPaths::findExecutable("uv").isEmpty()) {
        if (error) *error = "未找到 uv，请安装 uv，或在项目 .tools/uv/ 下提供 Linux 可执行文件 uv。";
        return false;
    }
    for (const QString &path : requiredPaths) {
        if (path.trimmed().isEmpty() || !QFileInfo::exists(path)) {
            if (error) *error = "所需文件或目录不存在：" + path;
            return false;
        }
    }
    return true;
}

QProcessEnvironment MainWindow::pythonEnvironment() const
{
    QProcessEnvironment environment = QProcessEnvironment::systemEnvironment();
    environment.insert("UV_CACHE_DIR", m_paths.cacheDir());
    environment.insert("UV_PROJECT_ENVIRONMENT", QDir(m_paths.projectRoot()).filePath(".venv"));
    environment.insert("PYTHONUNBUFFERED", "1");
    environment.insert("QTYOLO_PROJECT_ROOT", m_paths.projectRoot());
    return environment;
}

QStringList MainWindow::classNames() const
{
    QStringList names;
    QSqlQuery query(m_database.database());
    query.exec("SELECT name FROM class_info ORDER BY class_index");
    while (query.next()) names << query.value(0).toString();
    return names;
}

void MainWindow::saveCurrentAnnotationsToDatabase()
{
    if (m_annotation->imagePath().isEmpty()) return;
    const QImage image(m_annotation->imagePath());
    QString error;
    if (m_currentDatasetId < 0)
        m_currentDatasetId = m_database.upsertDataset(
            QFileInfo(m_annotation->imagePath()).dir().dirName(),
            QFileInfo(m_annotation->imagePath()).absolutePath(), &error);
    const qint64 imageId = m_database.upsertImage(
        m_currentDatasetId, m_annotation->imagePath(), image.width(), image.height(), &error);
    QVector<QVariantMap> items;
    for (const auto &annotation : m_annotation->annotations()) {
        items.append({{"classId",annotation.classId},{"x",annotation.normalizedRect.x()},
                      {"y",annotation.normalizedRect.y()},{"w",annotation.normalizedRect.width()},
                      {"h",annotation.normalizedRect.height()}});
    }
    if (!m_database.replaceAnnotations(imageId, items, &error))
        appendLog("标注数据库同步失败：" + error);
}

void MainWindow::handleTrainResult(const QJsonObject &result)
{
    const QVariantMap metrics = result.toVariantMap();
    QString error;
    const QString resultDir = result.value("save_dir").toString(m_currentTrainResultDir);
    m_currentTrainResultDir = resultDir;
    m_currentTrainLogPath = QDir(resultDir).filePath("train.log");
    m_database.finishTrainTask(m_currentTrainTaskId,
        result.value("status").toString("completed"), metrics, resultDir, &error);
    for (const QString &key : {"best", "last"}) {
        const QString path = result.value(key).toString();
        if (path.isEmpty()) continue;
        const QFileInfo file(path);
        m_database.addModel(m_currentTrainTaskId,
            {{"name",file.fileName()},{"format","pt"},{"precision","fp32"},{"path",file.absoluteFilePath()},
             {"fileSize",file.exists() ? file.size() : 0},{"inputSize",m_imageSize->value()}}, &error);
    }
    appendLog("训练指标与模型已写入数据库");
    refreshTrainResultImages(resultDir);
}

void MainWindow::refreshTrainResultImages(const QString &resultDir)
{
    struct TrainingImage {
        ImagePreview *preview;
        const char *fileName;
    };
    const TrainingImage images[] = {
        {m_normalizedConfusionPreview, "confusion_matrix_normalized.png"},
        {m_f1CurvePreview, "BoxF1_curve.png"},
        {m_prCurvePreview, "BoxPR_curve.png"},
    };

    for (const TrainingImage &item : images) {
        const QString fileName = QString::fromLatin1(item.fileName);
        const QImage image(QDir(resultDir).filePath(fileName));
        if (image.isNull()) {
            item.preview->setPlaceholder(QString("未找到或无法加载 %1").arg(fileName));
            item.preview->setImage({});
            continue;
        }
        item.preview->setImage(image);
    }
}

void MainWindow::handleModelResult(const QJsonObject &result)
{
    const QString path = result.value("path").toString();
    if (path.isEmpty()) return;
    if (result.value("status").toString() == "valid") {
        appendLog(QString("ONNX 验证通过，平均耗时 %1 ms").arg(result.value("average_ms").toDouble()));
        return;
    }
    const QString precision = result.value("precision").toString();
    if (precision == "fp32") m_onnxPath->setText(path);
    const bool quantized = precision == "int8" || precision == "uint8";
    QString error;
    const QFileInfo file(path);
    m_database.addModel(-1,
        {{"name",file.fileName()},{"format",result.value("format").toString("onnx")},
         {"precision",precision.isEmpty() ? "validated" : precision},{"path",file.absoluteFilePath()},
         {"sourcePath",quantized ? result.value("source_model").toString(m_onnxPath->text()) : m_ptPath->text()},
         {"inputSize",result.value("input_size").toInt(m_imageSize->value())},
         {"fileSize",result.value("file_size").toVariant()}}, &error);
    if (!error.isEmpty()) appendLog("模型登记失败：" + error);
    else appendLog("模型信息已写入数据库：" + path);
}
