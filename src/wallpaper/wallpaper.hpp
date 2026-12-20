#pragma once

#include <optional>

#include "parser/node.hpp"

namespace caelestia::cli::wallpaper {

struct SetArgs {
    QString path;
    std::optional<bool> smart;
    std::optional<bool> smartMode;
    std::optional<bool> smartFlavour;
};

struct RandomArgs {
    std::optional<QString> dir;
    std::optional<bool> smart;
    std::optional<bool> smartMode;
    std::optional<bool> smartFlavour;
};

parser::NodePtr parserNode();

int get(const parser::NoArgs& args, const parser::Context& context);
int set(const SetArgs& args, const parser::Context& context);
int random(const RandomArgs& args, const parser::Context& context);

} // namespace caelestia::cli::wallpaper
