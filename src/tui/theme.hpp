#pragma once

#include <qstringview.h>

#include <ftxui/dom/elements.hpp>

namespace caelestia::cli::tui {

struct Theme {
    bool ascii = false;
    ftxui::BorderStyle border = ftxui::ROUNDED;
};

[[nodiscard]] Theme themeFor(QStringView term);
void applyTheme(const Theme& theme);
[[nodiscard]] ftxui::Decorator scrollable(const Theme& theme);
[[nodiscard]] bool interactive(bool noConfirm);

} // namespace caelestia::cli::tui
