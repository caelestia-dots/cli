#include "font.hpp"

namespace caelestia::cli::font {

using Qt::StringLiterals::operator""_s;

parser::NodePtr parserNode() {
    return parser::group({
        .name = u"font"_s,
        .help = u"manage system fonts"_s,
        .children = {
            parser::leaf<GetArgs>({
                .name = u"get"_s,
                .help = u"print the current font families"_s,
                .options = {
                    parser::flag(&GetArgs::ui, u'u', u"ui"_s, u"print the UI font"_s),
                    parser::flag(&GetArgs::mono, u'm', u"mono"_s, u"print the monospace font"_s),
                },
                .run = get,
            }),
            parser::leaf<SetArgs>({
                .name = u"set"_s,
                .help = u"set the UI and monospace font families"_s,
                .options = {
                    parser::value(&SetArgs::ui, u'u', u"ui"_s, u"FAMILY"_s, u"the UI font family"_s),
                    parser::value(&SetArgs::mono, u'm', u"mono"_s, u"FAMILY"_s, u"the monospace font family"_s),
                    parser::value(&SetArgs::target, u't', u"target"_s, u"NAME"_s, u"only apply to a single target"_s),
                    parser::flag(&SetArgs::noApply, {}, u"no-apply"_s, u"save without applying to targets"_s),
                    parser::flag(&SetArgs::skipShell, {}, u"skip-shell"_s, u"do not update shell.json"_s),
                    parser::flag(&SetArgs::dryRun, {}, u"dry-run"_s, u"do not write files or run commands"_s),
                },
                .requireOption = true,
                .run = [](const SetArgs& args, const parser::Context& context) { return set(args, context); },
            }),
            parser::leaf<ApplyArgs>({
                .name = u"apply"_s,
                .help = u"apply the saved fonts to system targets"_s,
                .options = {
                    parser::value(&ApplyArgs::target, u't', u"target"_s, u"NAME"_s,
                        u"only apply to a single target"_s),
                    parser::flag(&ApplyArgs::skipShell, {}, u"skip-shell"_s, u"do not update shell.json"_s),
                    parser::flag(&ApplyArgs::dryRun, {}, u"dry-run"_s, u"do not write files or run commands"_s),
                },
                .run = [](const ApplyArgs& args, const parser::Context& context) { return apply(args, context); },
            }),
            parser::leaf<HookArgs>({
                .name = u"hook"_s,
                .help = u"update a font role and apply it"_s,
                .positionals = {
                    parser::positional(&HookArgs::role, u"ROLE"_s, u"the font role to update"_s,
                        { { u"ui"_s, u"ui"_s }, { u"mono"_s, u"mono"_s } }),
                    parser::rest(&HookArgs::rest, u"FAMILY"_s, u"the style id and font family"_s),
                },
                .run = [](const HookArgs& args, const parser::Context& context) { return hook(args, context); },
            }),
            parser::leaf<parser::NoArgs>({
                .name = u"targets"_s,
                .help = u"list supported font targets"_s,
                .run = targets,
            }),
        },
    });
}

} // namespace caelestia::cli::font
