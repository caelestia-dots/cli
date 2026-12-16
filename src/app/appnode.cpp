#include "common/apps.hpp"
#include "app.hpp"

namespace caelestia::cli::app {

using Qt::StringLiterals::operator""_s;

namespace {

parser::Choices<QString> appChoices() {
    parser::Choices<QString> choices;
    const auto names = common::appNames();
    for (const auto& name : names)
        choices.emplaceBack(name, name);
    return choices;
}

} // namespace

parser::NodePtr parserNode() {
    return parser::leaf<LaunchArgs>({
        .name = u"app"_s,
        .help = u"launch a default app"_s,
        .options = {
            parser::flag(&LaunchArgs::exec, u'e', u"exec"_s, u"run ARGS as a command in the shell inside the terminal"_s),
        },
        .positionals = {
            parser::positional(&LaunchArgs::app, u"APP"_s, u"the app to launch"_s, appChoices()),
            parser::passthrough(&LaunchArgs::args, u"ARGS"_s, u"arguments passed to the app"_s),
        },
        .app = [](int&, char**) -> std::unique_ptr<QCoreApplication> {
            return nullptr;
        },
        .run = launch,
    });
}

} // namespace caelestia::cli::app
