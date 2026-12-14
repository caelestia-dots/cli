#pragma once

#include <qstring.h>
#include <qstringlist.h>
#include <qstringview.h>
#include <qtypes.h>

#include <ftxui/dom/elements.hpp>

#include <string>
#include <utility>
#include <vector>

namespace caelestia::cli::tui {

struct Theme {
    bool ascii = false;
    ftxui::BorderStyle border = ftxui::ROUNDED;
    ftxui::Decorator line = ftxui::color(ftxui::Color::GrayDark);
    ftxui::Color accent = ftxui::Color::BlueLight;
    std::string cursor = "▌";
    std::string radioOn = "◉ ";
    std::string radioOff = "○ ";
    std::string checkOn = "▣ ";
    std::string checkOff = "□ ";
    std::string stepArrow = "›";
    std::string badge = "•";
};

enum class Step : quint8 {
    Configure,
    Review,
};

using Hints = std::vector<std::pair<std::string, std::string>>;

[[nodiscard]] Theme themeFor(QStringView term);
void applyTheme(const Theme& theme);
[[nodiscard]] ftxui::Decorator scrollable(const Theme& theme);
[[nodiscard]] bool interactive(bool noConfirm);

[[nodiscard]] ftxui::Element pane(
    const Theme& theme, int key, const std::string& title, bool active, ftxui::Element content);
[[nodiscard]] ftxui::Element cursorRow(const Theme& theme, bool active, ftxui::Element content);
[[nodiscard]] ftxui::Element cursorRow(const Theme& theme, bool active, ftxui::Element content, ftxui::Color cursor);
[[nodiscard]] ftxui::Element hints(const Hints& entries);
// centred box to stack over a view with dbox
[[nodiscard]] ftxui::Element popup(
    const Theme& theme, const std::string& title, const QStringList& lines, const Hints& keys);
[[nodiscard]] ftxui::Element page(
    const Theme& theme, const QString& title, Step step, ftxui::Element body, ftxui::Element footer);

} // namespace caelestia::cli::tui
