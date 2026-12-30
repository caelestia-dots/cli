#pragma once

#include <qstring.h>
#include <qtypes.h>

#include <optional>

#include "parser/node.hpp"

namespace caelestia::cli::dots {

enum class Command : quint8 {
    Install = 0,
    Update,
    Edit,
};

struct Args {
    std::optional<QString> config;
    std::optional<QString> source;
    std::optional<QString> branch;
    bool noUpgrade = false;
    bool noFlatpak = false;
    bool noBackup = false;
    bool noConfirm = false;
};

parser::NodePtr installNode();
parser::NodePtr updateNode();
parser::NodePtr editNode();

int run(Command command, const Args& args);

} // namespace caelestia::cli::dots
