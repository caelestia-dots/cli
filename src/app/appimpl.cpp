#include <qfileinfo.h>
#include <qstandardpaths.h>

#include <caelestia/config/config.hpp>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <utility>
#include <vector>

#include "common/error.hpp"
#include "app.hpp"

namespace caelestia::cli::app {

using Qt::StringLiterals::operator""_s;

namespace {

using Getter = QStringList (config::ConfigApps::*)() const;

const QList<std::pair<QString, Getter>>& appTable() {
    static const QList<std::pair<QString, Getter>> k_table{
        { u"shell"_s, &config::ConfigApps::shell },
        { u"terminal"_s, &config::ConfigApps::terminal },
        { u"browser"_s, &config::ConfigApps::browser },
        { u"editor"_s, &config::ConfigApps::editor },
        { u"fileExplorer"_s, &config::ConfigApps::fileExplorer },
        { u"audioSettings"_s, &config::ConfigApps::audioSettings },
    };
    return k_table;
}

bool programExists(const QString& program) {
    return !QStandardPaths::findExecutable(program).isEmpty() || QFileInfo(program).isExecutable();
}

QString fallbackShell() {
    const auto shell = qEnvironmentVariable("SHELL");
    return shell.isEmpty() ? u"/bin/sh"_s : shell;
}

} // namespace

QStringList appNames() {
    QStringList names;
    for (const auto& entry : appTable())
        names << entry.first;
    return names;
}

std::optional<QStringList> resolve(const QString& app, const QStringList& configured, const QStringList& extra,
    const std::function<bool(const QString&)>& exists) {
    if (!configured.isEmpty() && exists(configured.first()))
        return configured + extra;

    if (app == u"shell")
        return QStringList{ fallbackShell() } + extra;

    return std::nullopt;
}

int launch(const LaunchArgs& args, const parser::Context& context) {
    if (args.app.isEmpty())
        return parser::usageError(context, u"the following arguments are required: APP"_s);

    const auto entry = std::ranges::find(appTable(), args.app, &std::pair<QString, Getter>::first);
    if (entry == appTable().end())
        return parser::usageError(context, u"unknown app: "_s + args.app);

    const auto configured = (config::Config::instance().apps().*entry->second)();
    const auto resolved = resolve(args.app, configured, args.args, programExists);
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
