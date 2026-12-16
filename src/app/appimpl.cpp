#include <qfileinfo.h>
#include <qstandardpaths.h>

#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <vector>

#include "common/apps.hpp"
#include "common/error.hpp"
#include "app.hpp"

namespace caelestia::cli::app {

using Qt::StringLiterals::operator""_s;

namespace {

bool programExists(const QString& program) {
    return !QStandardPaths::findExecutable(program).isEmpty() || QFileInfo(program).isExecutable();
}

QString fallbackShell() {
    const auto shell = qEnvironmentVariable("SHELL");
    return shell.isEmpty() ? u"/bin/sh"_s : shell;
}

} // namespace

std::optional<QStringList> resolve(const QString& app, const QStringList& configured, const QStringList& extra,
    const std::function<bool(const QString&)>& exists) {
    if (!configured.isEmpty() && exists(configured.first()))
        return configured + extra;

    if (app == u"shell")
        return QStringList{ fallbackShell() } + extra;

    return std::nullopt;
}

QStringList shellExec(const QStringList& shell, const QStringList& command) {
    QStringList quoted;
    for (auto arg : command)
        quoted << u'\'' + arg.replace(u'\'', u"'\\''"_s) + u'\'';
    return shell + QStringList{ u"-ic"_s, u"exec "_s + quoted.join(u' ') };
}

int launch(const LaunchArgs& args, const parser::Context& context) {
    if (args.app.isEmpty())
        return parser::usageError(context, u"the following arguments are required: APP"_s);
    if (args.exec && args.app != u"terminal")
        return parser::usageError(context, u"-e/--exec is only allowed with the terminal app"_s);
    if (args.exec && args.args.isEmpty())
        return parser::usageError(context, u"-e/--exec requires a command in ARGS"_s);

    const auto configured = common::appArgv(args.app);
    if (configured.isEmpty())
        return parser::usageError(context, u"unknown app: "_s + args.app);

    auto extra = args.args;
    if (args.exec) {
        const auto shell = resolve(u"shell"_s, common::appArgv(u"shell"_s), {}, programExists);
        extra = shellExec(shell.value_or(QStringList()), extra);
    }

    const auto resolved = resolve(args.app, configured, extra, programExists);
    if (!resolved)
        return common::printError(
            u"Could not find the %1 program '%2'"_s.arg(args.app, configured.value(0)), context.json);

    std::vector<QByteArray> storage;
    for (const auto& arg : *resolved)
        storage.emplace_back(arg.toLocal8Bit());

    std::vector<char*> argv;
    argv.reserve(storage.size() + 1);
    for (auto& arg : storage)
        argv.push_back(arg.data());
    argv.push_back(nullptr);

    execvp(argv.front(), argv.data());
    return common::printError(
        u"Failed to run %1: %2"_s.arg(resolved->first(), QString::fromLocal8Bit(std::strerror(errno))), context.json);
}

} // namespace caelestia::cli::app
