#pragma once

#include <QObject>
#include <QProcess>
#include <QJsonObject>
#include <QProcessEnvironment>

class ProcessManager : public QObject
{
    Q_OBJECT
public:
    explicit ProcessManager(QObject *parent = nullptr);
    void start(const QString &taskName, const QString &program, const QStringList &arguments,
               const QString &workingDirectory,
               const QProcessEnvironment &environment = QProcessEnvironment::systemEnvironment());
    void stop();
    bool running() const;
    QString commandDescription() const;
    QString workingDirectory() const;
    QString taskName() const;

Q_SIGNALS:
    void output(const QString &text);
    void structuredResult(const QJsonObject &result);
    void started();
    void finished(bool success, int exitCode);

private:
    void consumeOutput(const QString &text);
    QProcess m_process;
    QString m_pendingOutput;
    QString m_command;
    QString m_workingDirectory;
    QString m_taskName;
};
