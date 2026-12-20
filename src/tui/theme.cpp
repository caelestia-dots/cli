#include "theme.hpp"

#include <ftxui/dom/node.hpp>
#include <ftxui/screen/screen.hpp>
#include <ftxui/screen/terminal.hpp>
#include <ftxui/util/autoreset.hpp>
#include <unistd.h>

#include <algorithm>
#include <memory>

namespace caelestia::cli::tui {

namespace {

constexpr int k_revealGap = 2;
constexpr int k_wheelRows = 3;
constexpr std::chrono::milliseconds k_doubleClick{ 400 };

class ScrollFrame : public ftxui::Node {
public:
    ScrollFrame(ftxui::Element child, ScrollState& state)
        : Node({ std::move(child) })
        , m_state(state) {}

    void ComputeRequirement() override {
        Node::ComputeRequirement();
        requirement_ = children_.front()->requirement();
    }

    void SetBox(ftxui::Box box) override {
        Node::SetBox(box);
        m_state.layout(box, requirement_.min_y);
        auto inner = box;
        inner.y_min = box.y_min - m_state.offset();
        inner.y_max = inner.y_min + std::max(requirement_.min_y, box.y_max - box.y_min + 1) - 1;
        children_.front()->SetBox(inner);
    }

    void Render(ftxui::Screen& screen) override {
        const ftxui::AutoReset<ftxui::Box> stencil(&screen.stencil, ftxui::Box::Intersection(box_, screen.stencil));
        children_.front()->Render(screen);
    }

private:
    ScrollState& m_state;
};

} // namespace

void ScrollState::reveal(qsizetype row) {
    m_reveal = static_cast<int>(row);
}

bool ScrollState::wheel(const ftxui::Mouse& mouse) {
    const auto up = mouse.button == ftxui::Mouse::WheelUp;
    if ((!up && mouse.button != ftxui::Mouse::WheelDown) || !m_box.Contain(mouse.x, mouse.y))
        return false;
    m_offset = std::clamp(m_offset + (up ? -k_wheelRows : k_wheelRows), 0, std::max(0, m_rows - height()));
    return true;
}

std::optional<qsizetype> ScrollState::rowAt(const ftxui::Mouse& mouse) const {
    if (!m_box.Contain(mouse.x, mouse.y))
        return std::nullopt;
    return m_offset + mouse.y - m_box.y_min;
}

void ScrollState::layout(const ftxui::Box& box, int rows) {
    m_box = box;
    m_rows = rows;
    if (m_reveal) {
        const auto visible = std::max(1, height());
        const auto gap = std::min(k_revealGap, (visible - 1) / 2);
        m_offset = std::clamp(m_offset, *m_reveal + gap - visible + 1, *m_reveal - gap);
        m_reveal.reset();
    }
    m_offset = std::clamp(m_offset, 0, std::max(0, m_rows - height()));
}

Click ClickTracker::classify(const ftxui::Mouse& mouse) {
    if (mouse.button != ftxui::Mouse::Left || mouse.motion != ftxui::Mouse::Pressed)
        return Click::None;
    const auto now = std::chrono::steady_clock::now();
    const auto repeat = m_last && now - *m_last <= k_doubleClick && mouse.x == m_x && mouse.y == m_y;
    m_last = repeat ? std::nullopt : std::optional(now);
    m_x = mouse.x;
    m_y = mouse.y;
    return repeat ? Click::Double : Click::Single;
}

qsizetype nearestSelectable(qsizetype from, qsizetype count, const std::function<bool(qsizetype)>& selectable) {
    const auto valid = [&](qsizetype i) {
        return i >= 0 && i < count && selectable(i);
    };
    for (qsizetype distance = 0; distance <= std::max(from, count); distance++) {
        if (valid(from + distance))
            return from + distance;
        if (valid(from - distance))
            return from - distance;
    }
    return -1;
}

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

ftxui::Decorator scrollable(const Theme& theme, ScrollState& state) {
    ftxui::Decorator frame = [&state](ftxui::Element child) -> ftxui::Element {
        return std::make_shared<ScrollFrame>(std::move(child), state);
    };
    if (theme.ascii)
        return frame;
    return ftxui::Decorator(ftxui::vscroll_indicator) | frame;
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

ftxui::Element popup(
    const Theme& theme, const std::string& title, const QStringList& lines, const Hints& keys, PopupStyle style) {
    const bool warning = style == PopupStyle::Warning;
    const auto edge = ftxui::Color(warning ? ftxui::Color::Yellow : ftxui::Color::White);
    auto heading = ftxui::text(" " + title + " ") | ftxui::bold;
    ftxui::Elements rows{ warning ? std::move(heading) | ftxui::color(edge) : std::move(heading) };
    for (const auto& line : lines)
        rows.push_back(ftxui::text(" " + line.toStdString() + " "));
    if (!keys.empty()) {
        rows.push_back(ftxui::text(""));
        rows.push_back(hints(keys));
    }
    const auto padded = ftxui::vbox({
        ftxui::text(""),
        ftxui::hbox({ ftxui::text(" "), ftxui::vbox(std::move(rows)), ftxui::text(" ") }),
        ftxui::text(""),
    });
    // the blank margin keeps the box from merging with lines underneath
    return padded | ftxui::borderStyled(theme.border, edge) | ftxui::borderEmpty | ftxui::clear_under | ftxui::center;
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
