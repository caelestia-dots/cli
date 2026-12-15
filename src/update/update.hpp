#pragma once

#include "parser/node.hpp"

namespace caelestia::cli::update {

struct Args {
    bool noConfirm = false;
};

parser::NodePtr parserNode();

int update(const Args& args, const parser::Context& context);

} // namespace caelestia::cli::update
