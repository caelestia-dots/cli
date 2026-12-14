#include "theme.hpp"

#include <ftxui/screen/terminal.hpp>
#include <unistd.h>

namespace caelestia::cli::tui {

Theme themeFor(QStringView term) {
    if (term == u"linux")
        return {
            .ascii = true,
            .border = ftxui::LIGHT,
            .line = ftxui::dim,
            .cursor = ">",
            .radioOn = "(*) ",
            .radioOff = "( ) ",
            .checkOn = "[x] ",
            .checkOff = "[ ] ",
            .stepArrow = ">",
            .badge = "*",
        };
    return {};
}

void applyTheme(const Theme& theme) {
    auto quirks = ftxui::Terminal::GetQuirks();
    quirks.SetComponentAscii(theme.ascii);
    ftxui::Terminal::SetQuirks(quirks);
}

ftxui::Decorator scrollable(const Theme& theme) {
    if (theme.ascii)
        return ftxui::yframe;
    return ftxui::Decorator(ftxui::vscroll_indicator) | ftxui::yframe;
}

bool interactive(bool noConfirm) {
    return !noConfirm && isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
}

ftxui::Element separator(const Theme& theme) {
    return ftxui::separatorStyled(theme.border) | theme.line;
}

ftxui::Element cursorRow(const Theme& theme, bool active, ftxui::Element content) {
    if (!active)
        return ftxui::hbox({ ftxui::text(" "), std::move(content) | ftxui::xflex });
    return ftxui::hbox({
        ftxui::text(theme.cursor) | ftxui::bold | ftxui::color(theme.accent),
        std::move(content) | ftxui::bold | ftxui::xflex,
    });
}

ftxui::Element hints(const Hints& entries) {
    ftxui::Elements out{ ftxui::text(" ") };
    for (const auto& [key, action] : entries) {
        out.push_back(ftxui::text(key) | ftxui::bold);
        out.push_back(ftxui::text(" " + action + "  ") | ftxui::dim);
    }
    return ftxui::hbox(std::move(out));
}

ftxui::Element popup(const Theme& theme, const std::string& title, const QStringList& lines, const Hints& keys) {
    const auto warning = ftxui::Color(ftxui::Color::Yellow);
    ftxui::Elements rows{ ftxui::text(" " + title + " ") | ftxui::bold | ftxui::color(warning) };
    for (const auto& line : lines)
        rows.push_back(ftxui::text(" " + line.toStdString() + " "));
    rows.push_back(ftxui::text(""));
    rows.push_back(hints(keys));
    // the blank margin keeps the box from merging with lines underneath
    return ftxui::vbox(std::move(rows)) | ftxui::borderStyled(theme.border, warning) | ftxui::borderEmpty |
           ftxui::clear_under | ftxui::center;
}

ftxui::Element page(const Theme& theme, const QString& title, Step step, ftxui::Element body, ftxui::Element footer) {
    const auto stepLabel = [&](const char* label, Step labelled) {
        const auto element = ftxui::text(label);
        return labelled == step ? element | ftxui::bold | ftxui::color(theme.accent) : element | ftxui::dim;
    };
    const auto gap = [] {
        return ftxui::emptyElement() | ftxui::size(ftxui::WIDTH, ftxui::EQUAL, 2);
    };

    // drawn over the top border; clear_under keeps its cells from taking the border colour
    auto heading = ftxui::hbox({
        gap(),
        ftxui::text(" " + title.toStdString() + " ") | ftxui::bold | ftxui::clear_under,
        ftxui::filler(),
        ftxui::hbox({
            ftxui::text(" "),
            stepLabel("Components", Step::Configure),
            ftxui::text(" " + theme.stepArrow + " ") | ftxui::dim,
            stepLabel("Review", Step::Review),
            ftxui::text(" "),
        }) | ftxui::clear_under,
        gap(),
    });
    const auto margin = [](ftxui::WidthOrHeight direction) {
        return ftxui::emptyElement() | ftxui::size(direction, ftxui::EQUAL, 1);
    };
    // the line style covers the whole border box, so the body clears its own cells
    auto frame = ftxui::dbox({
        ftxui::filler() | ftxui::borderStyled(theme.border) | theme.line,
        ftxui::hbox({
            margin(ftxui::WIDTH),
            ftxui::vbox({
                margin(ftxui::HEIGHT),
                std::move(body) | ftxui::clear_under | ftxui::flex,
                margin(ftxui::HEIGHT),
            }) | ftxui::flex,
            margin(ftxui::WIDTH),
        }),
        ftxui::vbox({ std::move(heading), ftxui::filler() }),
    });
    return ftxui::vbox({ std::move(frame) | ftxui::flex, std::move(footer) });
}

} // namespace caelestia::cli::tui
