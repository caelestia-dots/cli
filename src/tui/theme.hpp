#pragma once

#include <qstring.h>
#include <qstringlist.h>
#include <qstringview.h>
#include <qtypes.h>

#include <ftxui/component/mouse.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/box.hpp>

#include <chrono>
#include <functional>
#include <optional>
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

enum class PopupStyle : quint8 {
    Warning,
    Neutral,
};

// scroll position of a list, laid out by scrollable()
class ScrollState {
public:
    // scrolls on the next layout so the row keeps a gap from both edges
    void reveal(qsizetype row);
    // true when the event was a wheel turn over the list
    bool wheel(const ftxui::Mouse& mouse);
    // the row under the mouse, which may be past the last one
    [[nodiscard]] std::optional<qsizetype> rowAt(const ftxui::Mouse& mouse) const;
    void layout(const ftxui::Box& box, int rows);

    [[nodiscard]] int offset() const { return m_offset; }

private:
    int m_offset = 0;
    int m_rows = 0;
    ftxui::Box m_box{ .x_min = 0, .x_max = -1, .y_min = 0, .y_max = -1 };
    std::optional<int> m_reveal;

    [[nodiscard]] int height() const { return m_box.y_max - m_box.y_min + 1; }
};

enum class Click : quint8 {
    None,
    Single,
    Double,
};

class ClickTracker {
public:
    [[nodiscard]] Click classify(const ftxui::Mouse& mouse);

private:
    std::optional<std::chrono::steady_clock::time_point> m_last;
    int m_x = 0;
    int m_y = 0;
};

// closest index to from that is selectable, the one below on a tie; -1 when none
[[nodiscard]] qsizetype nearestSelectable(
    qsizetype from, qsizetype count, const std::function<bool(qsizetype)>& selectable);

[[nodiscard]] Theme themeFor(QStringView term);
void applyTheme(const Theme& theme);
[[nodiscard]] ftxui::Decorator scrollable(const Theme& theme, ScrollState& state);
[[nodiscard]] bool interactive(bool noConfirm);

[[nodiscard]] ftxui::Element pane(
    const Theme& theme, int key, const std::string& title, bool active, ftxui::Element content);
[[nodiscard]] ftxui::Element cursorRow(const Theme& theme, bool active, ftxui::Element content);
[[nodiscard]] ftxui::Element cursorRow(const Theme& theme, bool active, ftxui::Element content, ftxui::Color cursor);
[[nodiscard]] ftxui::Element hints(const Hints& entries);
// centred box to stack over a view with dbox
[[nodiscard]] ftxui::Element popup(const Theme& theme, const std::string& title, const QStringList& lines,
    const Hints& keys, PopupStyle style = PopupStyle::Warning);
[[nodiscard]] ftxui::Element page(
    const Theme& theme, const QString& title, Step step, ftxui::Element body, ftxui::Element footer);

} // namespace caelestia::cli::tui
