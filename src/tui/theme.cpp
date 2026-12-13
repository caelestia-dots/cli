#include "theme.hpp"

#include <ftxui/screen/terminal.hpp>
#include <unistd.h>

namespace caelestia::cli::tui {

Theme themeFor(QStringView term) {
    if (term == u"linux")
        return { .ascii = true, .border = ftxui::LIGHT };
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

} // namespace caelestia::cli::tui
