#include "theme.hpp"

#include <ftxui/screen/terminal.hpp>
#include <unistd.h>

#include <algorithm>

namespace caelestia::cli::tui {

namespace {

constexpr int k_maxWidth = 100;

} // namespace

Theme themeFor(QStringView term) {
    if (term == u"linux")
        return {
            .ascii = true,
            .border = ftxui::LIGHT,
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

int frameWidth() {
    return std::min(ftxui::Terminal::Size().dimx, k_maxWidth);
}

ftxui::Element separator(const Theme& theme) {
    return ftxui::separatorStyled(theme.border) | ftxui::color(theme.borderColor);
}

ftxui::Element cursorRow(const Theme& theme, bool active, ftxui::Element content) {
    if (!active)
        return ftxui::hbox({ ftxui::text(" "), std::move(content) | ftxui::xflex });
    return ftxui::hbox({
        ftxui::text(theme.cursor) | ftxui::color(theme.accent),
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

    // drawn over the top border, so only the text cells replace it
    auto heading = ftxui::hbox({
        gap(),
        ftxui::text(" " + title.toStdString() + " ") | ftxui::bold,
        ftxui::filler(),
        ftxui::text(" "),
        stepLabel("Components", Step::Configure),
        ftxui::text(" " + theme.stepArrow + " ") | ftxui::dim,
        stepLabel("Review", Step::Review),
        ftxui::text(" "),
        gap(),
    });
    auto frame = ftxui::dbox({
        std::move(body) | ftxui::borderStyled(theme.border, theme.borderColor),
        ftxui::vbox({ std::move(heading), ftxui::filler() }),
    });
    return ftxui::vbox({ std::move(frame) | ftxui::flex, std::move(footer) }) |
           ftxui::size(ftxui::WIDTH, ftxui::EQUAL, frameWidth()) | ftxui::hcenter;
}

} // namespace caelestia::cli::tui
