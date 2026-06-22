#include "processmanager.h"

#include <QJsonDocument>
#include <QJsonParseError>
#include <QRegularExpression>

namespace {
QString quoteArgument(QString value)
{
    if (!value.contains(QRegularExpression(R"([\s"])")))
        return value;
    value.replace('"', "\\\"");
    return '"' + value + '"';
}
}

ProcessManager::ProcessManager(QObject *parent) : QObject(parent)
{
    m_process.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_process, &QProcess::readyReadStandardOutput, this, [this] {
        consumeOutput(QString::fromLocal8Bit(m_process.readAllStandardOutput()));
    });
    connect(&m_process, &QProcess::started, this, &ProcessManager::started);
    connect(&m_process, &QProcess::errorOccurred, this, [this](QProcess::ProcessError) {
        Q_EMIT output("进程错误：" + m_process.errorString() + "\n");
    });
    connect(&m_process, qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
            this, [this](int code, QProcess::ExitStatus status) {
        if (!m_pendingOutput.isEmpty()) {
            consumeOutput("\n");
        }
        Q_EMIT finished(status == QProcess::NormalExit && code == 0, code);
    });
}

void ProcessManager::start(const QString &taskName, const QString &program,
                           const QStringList &arguments, const QString &workingDirectory,
                           const QProcessEnvironment &environment)
{
    if (running()) return;
    m_taskName = taskName;
    m_workingDirectory = workingDirectory;
    m_command = quoteArgument(program);
    for (const QString &argument : arguments)
        m_command += " " + quoteArgument(argument);
    m_pendingOutput.clear();
    m_process.setWorkingDirectory(workingDirectory);
    m_process.setProcessEnvironment(environment);
    Q_EMIT output(QString("任务：%1\n工作目录：%2\n命令：%3\n")
                  .arg(taskName, workingDirectory, m_command));
    m_process.start(program, arguments);
}

void ProcessManager::stop()
{
    if (!running()) return;
    m_process.terminate();
    if (!m_process.waitForFinished(3000)) m_process.kill();
}

bool ProcessManager::running() const { return m_process.state() != QProcess::NotRunning; }
QString ProcessManager::commandDescription() const { return m_command; }
QString ProcessManager::workingDirectory() const { return m_workingDirectory; }
QString ProcessManager::taskName() const { return m_taskName; }

void ProcessManager::consumeOutput(const QString &text)
{
    m_pendingOutput += text;
    int newline = -1;
    while ((newline = m_pendingOutput.indexOf('\n')) >= 0) {
        QString line = m_pendingOutput.left(newline);
        m_pendingOutput.remove(0, newline + 1);
        if (line.endsWith('\r')) line.chop(1);
        Q_EMIT output(line + "\n");
        const QString prefix = QStringLiteral("QTYOLO_RESULT=");
        if (!line.startsWith(prefix)) continue;
        QJsonParseError error;
        const QJsonDocument document = QJsonDocument::fromJson(
            line.mid(prefix.size()).toUtf8(), &error);
        if (error.error == QJsonParseError::NoError && document.isObject())
            Q_EMIT structuredResult(document.object());
        else
            Q_EMIT output("结构化结果解析失败：" + error.errorString() + "\n");
    }
}
