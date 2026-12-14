#pragma once

#include "parser/node.hpp"

namespace caelestia::cli::install {

struct Args {
    std::optional<QString> aurHelper;
    std::optional<QString> enableComponents;
    std::optional<QString> disableComponents;
    bool noConfirm = false;
};

parser::NodePtr parserNode();

int install(const Args& args, const parser::Context& context);

} // namespace caelestia::cli::install
