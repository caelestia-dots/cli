#pragma once

#include <qstring.h>
#include <qstringlist.h>

#include <functional>
#include <optional>

#include "parser/node.hpp"

namespace caelestia::cli::app {

struct LaunchArgs {
    QString app;
    QStringList args;
    bool exec = false;
};

parser::NodePtr parserNode();

std::optional<QStringList> resolve(const QString& app, const QStringList& configured, const QStringList& extra,
    const std::function<bool(const QString&)>& exists);

QStringList shellExec(const QStringList& shell, const QStringList& command);

int launch(const LaunchArgs& args, const parser::Context& context);

} // namespace caelestia::cli::app
