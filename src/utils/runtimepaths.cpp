#include "runtimepaths.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QStandardPaths>

RuntimePaths RuntimePaths::discover()
{
    const QString envRoot = qEnvironmentVariable("QTYOLO_PROJECT_ROOT");
#ifdef QTYOLO_SOURCE_DIR
    const QString sourceRoot = QString::fromUtf8(QTYOLO_SOURCE_DIR);
#else
    const QString sourceRoot;
#endif
    return fromExecutable(QCoreApplication::applicationDirPath(), envRoot, sourceRoot);
}

RuntimePaths RuntimePaths::fromExecutable(const QString &executableDir,
                                          const QString &environmentRoot,
                                          const QString &compiledSourceRoot)
{
    RuntimePaths paths;
    paths.m_executable = QCoreApplication::applicationFilePath();

    if (isProjectRoot(environmentRoot))
        paths.m_root = QFileInfo(environmentRoot).absoluteFilePath();
    if (paths.m_root.isEmpty())
        paths.m_root = searchUpward(executableDir);
    if (paths.m_root.isEmpty() && isProjectRoot(compiledSourceRoot))
        paths.m_root = QFileInfo(compiledSourceRoot).absoluteFilePath();
    if (paths.m_root.isEmpty()) {
        const QString bundled = QDir(executableDir).filePath("resources");
        if (isProjectRoot(bundled)) {
            paths.m_root = QFileInfo(bundled).absoluteFilePath();
            paths.m_outputRoot = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
        }
#ifndef Q_OS_WIN
        if (paths.m_root.isEmpty()) {
            const QString installed = QDir(executableDir).filePath("../share/QtYoloSystem");
            if (isProjectRoot(installed)) {
                paths.m_root = QFileInfo(installed).absoluteFilePath();
                paths.m_outputRoot = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
            }
        }
#endif
    }
    if (paths.m_root.isEmpty()) {
        paths.m_root = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
        QDir().mkpath(paths.m_root);
    }
    if (paths.m_outputRoot.isEmpty())
        paths.m_outputRoot = paths.m_root;
    QDir().mkpath(paths.m_outputRoot);
    return paths;
}

bool RuntimePaths::isProjectRoot(const QString &path)
{
    return !path.isEmpty()
        && QFileInfo::exists(QDir(path).filePath("pyproject.toml"))
        && QDir(QDir(path).filePath("python")).exists();
}

QString RuntimePaths::searchUpward(QString path)
{
    QDir dir(path);
    for (int i = 0; i < 8; ++i) {
        if (isProjectRoot(dir.absolutePath()))
            return dir.absolutePath();
        if (!dir.cdUp())
            break;
    }
    return {};
}

QString RuntimePaths::projectRoot() const { return m_root; }
QString RuntimePaths::scriptPath(const QString &name) const { return QDir(m_root).filePath("python/" + name); }
QString RuntimePaths::dataDir() const { return QDir(m_outputRoot).filePath("data"); }
QString RuntimePaths::modelsDir() const { return QDir(m_outputRoot).filePath("models"); }
QString RuntimePaths::runsDir() const { return QDir(m_outputRoot).filePath("runs"); }
QString RuntimePaths::resultsDir() const { return QDir(m_outputRoot).filePath("results"); }
QString RuntimePaths::cacheDir() const { return QDir(m_outputRoot).filePath(".uv-cache"); }
QString RuntimePaths::executablePath() const { return m_executable; }
bool RuntimePaths::hasPythonResources() const { return isProjectRoot(m_root); }

QString RuntimePaths::uvProgram() const
{
#ifdef Q_OS_WIN
    const QString local = QDir(m_root).filePath(".tools/uv/uv.exe");
#else
    const QString local = QDir(m_root).filePath(".tools/uv/uv");
#endif
    if (QFileInfo::exists(local))
        return local;
    const QString system = QStandardPaths::findExecutable("uv");
    return system.isEmpty() ? QStringLiteral("uv") : system;
}
