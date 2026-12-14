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
            .accent = ftxui::Color::Cyan,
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

ftxui::Element pane(const Theme& theme, int key, const std::string& title, bool active, ftxui::Element content) {
    const auto label = [&](const std::string& text) {
        const auto element = ftxui::text(text);
        // clear_under resets the styles applied outside it
        return (active ? element | ftxui::bold | ftxui::color(ftxui::Color::Green) : element) | ftxui::clear_under;
    };
    const auto margin = [](ftxui::WidthOrHeight direction) {
        return ftxui::emptyElement() | ftxui::size(direction, ftxui::EQUAL, 1);
    };
    // the line style covers the whole border box, so the content clears its own cells
    return ftxui::dbox({
        ftxui::filler() | ftxui::borderStyled(theme.border) | (active ? ftxui::color(ftxui::Color::Green) : theme.line),
        ftxui::hbox({
            margin(ftxui::WIDTH),
            ftxui::vbox({
                margin(ftxui::HEIGHT),
                std::move(content) | ftxui::clear_under | ftxui::flex,
                margin(ftxui::HEIGHT),
            }) | ftxui::flex,
            margin(ftxui::WIDTH),
        }),
        // the gaps around the key let the border show through
        ftxui::vbox({
            ftxui::hbox({
                ftxui::emptyElement() | ftxui::size(ftxui::WIDTH, ftxui::EQUAL, 2),
                label("[" + std::to_string(key) + "]"),
                margin(ftxui::WIDTH),
                label(title),
            }),
            ftxui::filler(),
        }),
    });
}

ftxui::Element cursorRow(const Theme& theme, bool active, ftxui::Element content) {
    return cursorRow(theme, active, std::move(content), theme.accent);
}

ftxui::Element cursorRow(const Theme& theme, bool active, ftxui::Element content, ftxui::Color cursor) {
    if (!active)
        return ftxui::hbox({ ftxui::text(" "), std::move(content) | ftxui::xflex });
    return ftxui::hbox({
        ftxui::text(theme.cursor) | ftxui::bold | ftxui::color(cursor),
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

    auto heading = ftxui::hbox({
        ftxui::text(" " + title.toStdString()) | ftxui::bold,
        ftxui::filler(),
        stepLabel("Components", Step::Configure),
        ftxui::text(" " + theme.stepArrow + " ") | ftxui::dim,
        stepLabel("Review", Step::Review),
        ftxui::text(" "),
    });
    return ftxui::vbox({ std::move(heading), std::move(body) | ftxui::flex, std::move(footer) });
}

} // namespace caelestia::cli::tui
