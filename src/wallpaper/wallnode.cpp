#include "wallpaper.hpp"

namespace caelestia::cli::wallpaper {

using Qt::StringLiterals::operator""_s;

namespace {

template <typename T> QList<parser::Option<T>> smartOptions() {
    return {
        parser::toggle(&T::smart, u"smart"_s, u"pick the scheme mode and flavour from the wallpaper"_s),
        parser::toggle(&T::smartMode, u"smart-mode"_s, u"pick the scheme mode from the wallpaper"_s),
        parser::toggle(&T::smartFlavour, u"smart-flavour"_s, u"pick the scheme flavour from the wallpaper"_s),
    };
}

} // namespace

parser::NodePtr parserNode() {
    return parser::group({
        .name = u"wallpaper"_s,
        .help = u"manage the wallpaper"_s,
        .children = {
            parser::leaf<parser::NoArgs>({
                .name = u"get"_s,
                .help = u"print the current wallpaper path"_s,
                .run = get,
            }),
            parser::leaf<SetArgs>({
                .name = u"set"_s,
                .help = u"switch to a wallpaper"_s,
                .options = smartOptions<SetArgs>(),
                .positionals = {
                    parser::positional(&SetArgs::path, u"PATH"_s, u"the wallpaper to switch to"_s),
                },
                .run = set,
            }),
            parser::leaf<RandomArgs>({
                .name = u"random"_s,
                .help = u"switch to a random wallpaper"_s,
                .options = smartOptions<RandomArgs>(),
                .positionals = {
                    parser::positional(&RandomArgs::dir, u"DIR"_s, u"the directory to pick from"_s),
                },
                .run = random,
            }),
        },
    });
}

} // namespace caelestia::cli::wallpaper
