#pragma once

#include <QString>

class RuntimePaths
{
public:
    static RuntimePaths discover();
    static RuntimePaths fromExecutable(const QString &executableDir,
                                       const QString &environmentRoot = {},
                                       const QString &compiledSourceRoot = {});

    QString projectRoot() const;
    QString scriptPath(const QString &name) const;
    QString uvProgram() const;
    QString dataDir() const;
    QString modelsDir() const;
    QString runsDir() const;
    QString resultsDir() const;
    QString cacheDir() const;
    QString executablePath() const;
    bool hasPythonResources() const;

private:
    static bool isProjectRoot(const QString &path);
    static QString searchUpward(QString path);
    QString m_root;
    QString m_outputRoot;
    QString m_executable;
};
