#include "update.hpp"

namespace caelestia::cli::update {

using Qt::StringLiterals::operator""_s;

parser::NodePtr parserNode() {
    return parser::leaf<Args>({
        .name = u"update"_s,
        .help = u"update the Caelestia dotfiles"_s,
        .options = {
            parser::flag(&Args::noConfirm, {}, u"noconfirm"_s, u"use defaults for all prompts"_s),
        },
        .run = update,
    });
}

} // namespace caelestia::cli::update
