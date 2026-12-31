#pragma once

#include <qlist.h>
#include <qstring.h>
#include <qstringlist.h>

#include <functional>

namespace caelestia::cli::font {

struct CommandResult {
    bool succeeded = false;
    int exitCode = -1;
    QString stdOut;
    QString stdErr;
};

using CommandRunner = std::function<CommandResult(const QString& program, const QStringList& args)>;

struct ApplyOptions {
    QString ui;
    QString mono;
    QString target;
    bool skipShell = false;
    bool dryRun = false;
    QStringList disabledTargets;
    CommandRunner runner;
};

struct ApplyResult {
    QStringList applied;
    QStringList warnings;
};

struct TargetInfo {
    QString name;
    bool enabled = true;
    bool detected = false;
};

CommandRunner defaultCommandRunner();
QString homeDir();
QString configDir();
QString configPath(const QString& relative);
QString fontsPath();
bool writeAtomic(const QString& path, const QByteArray& data, QString* error = nullptr);
QStringList targetNames();
bool isKnownTarget(const QString& name);
QList<TargetInfo> targetInfos(const QStringList& disabledTargets);
ApplyResult applyFonts(const ApplyOptions& options);

} // namespace caelestia::cli::font
