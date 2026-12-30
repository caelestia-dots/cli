#include "dots.hpp"

namespace caelestia::cli::dots {

using Qt::StringLiterals::operator""_s;

namespace {

parser::Option<Args> noUpgrade() {
    return parser::flag(&Args::noUpgrade, {}, u"no-upgrade"_s, u"do not upgrade system packages"_s);
}

parser::Option<Args> noFlatpak() {
    return parser::flag(&Args::noFlatpak, {}, u"no-flatpak"_s, u"do not upgrade Flatpak packages"_s);
}

parser::Option<Args> noConfirm() {
    return parser::flag(&Args::noConfirm, {}, u"noconfirm"_s, u"use defaults for all prompts"_s);
}

} // namespace

parser::NodePtr installNode() {
    return parser::leaf<Args>({
        .name = u"install"_s,
        .help = u"install the Caelestia dotfiles"_s,
        .options = {
            parser::value(&Args::source, {}, u"source"_s, u"URL"_s, u"use a custom dots source"_s),
            parser::value(&Args::branch, {}, u"branch"_s, u"NAME"_s, u"use a custom dots branch"_s),
            parser::value(&Args::config, {}, u"config"_s, u"FILE"_s, u"a JSON file with the config to install"_s),
            parser::flag(&Args::noBackup, {}, u"no-backup"_s, u"do not back up the files to overwrite"_s),
            noUpgrade(),
            noFlatpak(),
            noConfirm(),
        },
        .run =
            [](const Args& args, const parser::Context&) {
                return run(Command::Install, args);
            },
    });
}

parser::NodePtr updateNode() {
    return parser::leaf<Args>({
        .name = u"update"_s,
        .help = u"update the Caelestia dotfiles"_s,
        .options = {
            parser::value(&Args::source, {}, u"source"_s, u"URL"_s, u"move to another dots source"_s),
            parser::value(&Args::branch, {}, u"branch"_s, u"NAME"_s, u"move to another dots branch"_s),
            noUpgrade(),
            noFlatpak(),
            noConfirm(),
        },
        .run =
            [](const Args& args, const parser::Context&) {
                return run(Command::Update, args);
            },
    });
}

parser::NodePtr editNode() {
    return parser::leaf<Args>({
        .name = u"edit"_s,
        .help = u"change the components of the Caelestia dotfiles"_s,
        .options = {
            parser::value(&Args::config, {}, u"config"_s, u"FILE"_s, u"a JSON file with the new config"_s),
            noConfirm(),
        },
        .run =
            [](const Args& args, const parser::Context&) {
                return run(Command::Edit, args);
            },
    });
}

} // namespace caelestia::cli::dots
