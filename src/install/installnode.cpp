#include "install.hpp"

namespace caelestia::cli::install {

using Qt::StringLiterals::operator""_s;

parser::NodePtr parserNode() {
    return parser::leaf<Args>({
        .name = u"install"_s,
        .help = u"install the Caelestia dotfiles"_s,
        .options = {
            parser::value(&Args::aurHelper, {}, u"aur-helper"_s, u"HELPER"_s, u"the AUR helper to use"_s),
            parser::value(&Args::enableComponents, {}, u"enable-components"_s, u"LIST"_s,
                u"comma-separated list of components to enable"_s),
            parser::value(&Args::disableComponents, {}, u"disable-components"_s, u"LIST"_s,
                u"comma-separated list of components to disable"_s),
            parser::flag(&Args::noConfirm, {}, u"noconfirm"_s, u"use defaults for all prompts"_s),
        },
        .run = install,
    });
}

} // namespace caelestia::cli::install
