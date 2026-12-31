#pragma once

#include <qstring.h>
#include <qstringlist.h>

#include <optional>

#include "parser/node.hpp"
#include "appliers.hpp"

namespace caelestia::cli::font {

struct GetArgs {
    bool ui = false;
    bool mono = false;
};

struct SetArgs {
    std::optional<QString> ui;
    std::optional<QString> mono;
    std::optional<QString> target;
    bool noApply = false;
    bool skipShell = false;
    bool dryRun = false;
};

struct ApplyArgs {
    std::optional<QString> target;
    bool skipShell = false;
    bool dryRun = false;
};

struct HookArgs {
    QString role;
    QStringList rest;
};

parser::NodePtr parserNode();
QString statePath();

int get(const GetArgs& args, const parser::Context& context);
int set(const SetArgs& args, const parser::Context& context, const CommandRunner& runner = {});
int apply(const ApplyArgs& args, const parser::Context& context, const CommandRunner& runner = {});
int hook(const HookArgs& args, const parser::Context& context, const CommandRunner& runner = {});
int targets(const parser::NoArgs& args, const parser::Context& context);

} // namespace caelestia::cli::font
