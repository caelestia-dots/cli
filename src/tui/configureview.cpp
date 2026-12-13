#include "tui/configureview.hpp"

#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>

#include <algorithm>
#include <memory>
#include <utility>

using Qt::StringLiterals::operator""_s;

namespace caelestia::cli::tui {

namespace {

constexpr int k_menuWidth = 24;

class ConfigureView {
public:
    ConfigureView(ConfigureModel& model, const Theme& theme, ConfigureViewOptions options)
        : m_model(model)
        , m_theme(theme)
        , m_options(std::move(options)) {}

    ftxui::Element render() {
        const auto problems = m_model.problems();
        auto hint = problems.isEmpty()
                        ? ftxui::text(" Up/Down move  Enter/Right open  Space toggle  Esc back  q abort") | ftxui::dim
                        : ftxui::text(" " + problems.join(u"; "_s).toStdString()) | ftxui::color(ftxui::Color::Red);

        auto frame = ftxui::vbox({
                         ftxui::text(" " + m_options.title.toStdString()) | ftxui::bold,
                         ftxui::separatorStyled(m_theme.border),
                         ftxui::hbox({
                             renderMenu() | ftxui::size(ftxui::WIDTH, ftxui::EQUAL, k_menuWidth),
                             ftxui::separatorStyled(m_theme.border),
                             renderPane() | ftxui::flex,
                         }) | ftxui::flex,
                     }) |
                     ftxui::borderStyled(m_theme.border);
        return ftxui::vbox({ std::move(frame) | ftxui::flex, std::move(hint) });
    }

    bool onEvent(const ftxui::Event& event) { return m_inPane ? paneEvent(event) : menuEvent(event); }

private:
    ConfigureModel& m_model;
    Theme m_theme;
    ConfigureViewOptions m_options;
    bool m_inPane = false;
    qsizetype m_menu = 0;
    qsizetype m_member = 0;

    [[nodiscard]] qsizetype groupCount() const { return m_model.groups().size(); }

    [[nodiscard]] qsizetype menuCount() const { return groupCount() + 2; }

    [[nodiscard]] const dots::Group* currentGroup() const {
        return m_menu < groupCount() ? &m_model.groups().at(m_menu) : nullptr;
    }

    static QString marker(bool single, bool on) {
        if (single)
            return on ? u"(*) "_s : u"( ) "_s;
        return on ? u"[x] "_s : u"[ ] "_s;
    }

    static ftxui::Element row(const QString& text, bool selected, bool focused) {
        auto line = ftxui::text(" " + text.toStdString());
        if (selected)
            return line | (focused ? ftxui::inverted : ftxui::bold);
        return line;
    }

    [[nodiscard]] ftxui::Element renderMenu() const {
        ftxui::Elements rows;
        const auto& groups = m_model.groups();
        for (qsizetype i = 0; i < groups.size(); i++)
            rows.push_back(row(groups.at(i).displayName(), i == m_menu, !m_inPane));
        rows.push_back(ftxui::separatorStyled(m_theme.border));
        rows.push_back(row(u"Review"_s, m_menu == groupCount(), !m_inPane));
        rows.push_back(row(u"Abort"_s, m_menu == groupCount() + 1, !m_inPane));
        return ftxui::vbox(std::move(rows));
    }

    [[nodiscard]] ftxui::Element renderPane() const {
        const auto* group = currentGroup();
        if (group == nullptr)
            return ftxui::emptyElement();

        ftxui::Elements rows;
        if (const auto limits = ConfigureModel::limits(*group); !limits.isEmpty())
            rows.push_back(ftxui::text(" " + limits.toStdString()) | ftxui::dim);
        const auto single = ConfigureModel::single(*group);
        for (qsizetype i = 0; i < group->members.size(); i++) {
            const auto& name = group->members.at(i).name;
            const auto on = m_model.picked(group->name, name);
            auto text = marker(single, on) + name;
            if (m_model.isNew(group->name, name))
                text += u" (new)"_s;
            rows.push_back(row(text, m_inPane && i == m_member, true));
        }
        rows.push_back(ftxui::text(""));
        rows.push_back(ftxui::text((u" Current: "_s + m_model.summary(group->name)).toStdString()));
        return ftxui::vbox(std::move(rows));
    }

    static void call(const std::function<void()>& fn) {
        if (fn)
            fn();
    }

    void openPane() {
        const auto* group = currentGroup();
        if (group == nullptr || group->members.isEmpty())
            return;
        m_inPane = true;
        m_member = 0;
    }

    void activateMenu() {
        if (m_menu < groupCount()) {
            openPane();
        } else if (m_menu == groupCount()) {
            if (m_model.problems().isEmpty())
                call(m_options.review);
        } else {
            call(m_options.abort);
        }
    }

    bool menuEvent(const ftxui::Event& event) {
        if (event == ftxui::Event::Character('q')) {
            call(m_options.abort);
        } else if (event == ftxui::Event::ArrowDown) {
            m_menu = std::min(m_menu + 1, menuCount() - 1);
        } else if (event == ftxui::Event::ArrowUp) {
            m_menu = std::max(qsizetype{ 0 }, m_menu - 1);
        } else if (event == ftxui::Event::Return) {
            activateMenu();
        } else if (event == ftxui::Event::ArrowRight) {
            openPane();
        } else {
            return false;
        }
        return true;
    }

    bool paneEvent(const ftxui::Event& event) {
        const auto* group = currentGroup();
        if (event == ftxui::Event::Escape || event == ftxui::Event::ArrowLeft) {
            m_inPane = false;
        } else if (event == ftxui::Event::ArrowDown) {
            m_member = std::min(m_member + 1, group->members.size() - 1);
        } else if (event == ftxui::Event::ArrowUp) {
            m_member = std::max(qsizetype{ 0 }, m_member - 1);
        } else if (event == ftxui::Event::Character(' ') || event == ftxui::Event::Return) {
            m_model.toggle(group->name, group->members.at(m_member).name);
        } else {
            return false;
        }
        return true;
    }
};

} // namespace

ftxui::Component configureView(ConfigureModel& model, const Theme& theme, ConfigureViewOptions options) {
    const auto view = std::make_shared<ConfigureView>(model, theme, std::move(options));
    return ftxui::CatchEvent(ftxui::Renderer([view] {
        return view->render();
    }),
        [view](const ftxui::Event& event) {
            return view->onEvent(event);
        });
}

} // namespace caelestia::cli::tui
