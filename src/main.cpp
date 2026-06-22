#include "mainwindow.h"
#include "utils/runtimepaths.h"

#include <QApplication>
#include <QDir>
#include <QFileInfo>
#include <QStandardPaths>

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);
    QApplication::setApplicationName("QtYoloSystem");
    QApplication::setOrganizationName("QtYolo");
    const RuntimePaths paths = RuntimePaths::discover();
    qputenv("UV_CACHE_DIR", paths.cacheDir().toUtf8());
    qputenv("QTYOLO_PROJECT_ROOT", paths.projectRoot().toUtf8());

    MainWindow window;
    window.show();
    return app.exec();
}
