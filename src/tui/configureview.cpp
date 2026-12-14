#include "tui/configureview.hpp"

#include <qstringlist.h>

#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>

#include <algorithm>
#include <memory>
#include <string>
#include <utility>

using Qt::StringLiterals::operator""_s;

namespace caelestia::cli::tui {

namespace {

constexpr int k_menuWidth = 24;

class ConfigureView {
public:
    ConfigureView(ConfigureModel& model, Theme theme, ConfigureViewOptions options)
        : m_model(model)
        , m_theme(std::move(theme))
        , m_options(std::move(options)) {}

    ftxui::Element render() {
        const auto problems = m_model.problems();
        auto footer = problems.isEmpty()
                          ? hints(keys())
                          : ftxui::text(" " + problems.join(u"; "_s).toStdString()) | ftxui::color(ftxui::Color::Red);

        auto body = ftxui::hbox({
            renderMenu() | ftxui::size(ftxui::WIDTH, ftxui::EQUAL, k_menuWidth),
            separator(m_theme),
            renderPane() | ftxui::flex,
        });
        auto view = page(m_theme, m_options.title, Step::Configure, std::move(body), std::move(footer));
        if (m_problems.isEmpty())
            return view;
        return ftxui::dbox({
            std::move(view),
            popup(m_theme, "Cannot review yet", m_problems, { { "Enter", "dismiss" } }),
        });
    }

    bool onEvent(const ftxui::Event& event) {
        if (!m_problems.isEmpty()) {
            if (event == ftxui::Event::Return || event == ftxui::Event::Escape || event == ftxui::Event::Character(' '))
                m_problems.clear();
            return true;
        }
        if (event == ftxui::Event::Character('q')) {
            call(m_options.abort);
            return true;
        }
        if (event == ftxui::Event::Character('r')) {
            m_inPane = false;
            m_menu = groupCount();
            return true;
        }
        return m_inPane ? paneEvent(event) : menuEvent(event);
    }

private:
    ConfigureModel& m_model;
    Theme m_theme;
    ConfigureViewOptions m_options;
    bool m_inPane = false;
    qsizetype m_menu = 0;
    qsizetype m_member = 0;
    QStringList m_problems;

    [[nodiscard]] Hints keys() const {
        if (m_inPane)
            return {
                { "Up/Down", "move" },
                { "Space", "toggle" },
                { "Esc", "back" },
                { "r", "review" },
                { "q", "abort" },
            };
        return {
            { "Up/Down", "move" },
            { "Enter", "open" },
            { "r", "review" },
            { "q", "abort" },
        };
    }

    [[nodiscard]] qsizetype groupCount() const { return m_model.groups().size(); }

    [[nodiscard]] qsizetype menuCount() const { return groupCount() + 2; }

    [[nodiscard]] const dots::Group* currentGroup() const {
        return m_menu < groupCount() ? &m_model.groups().at(m_menu) : nullptr;
    }

    [[nodiscard]] qsizetype picks(const dots::Group& group) const {
        return m_model.config().groups.value(group.name).size();
    }

    // most picks the group can hold
    [[nodiscard]] static qsizetype capacity(const dots::Group& group) {
        const auto members = group.members.size();
        return group.max > 0 ? std::min<qsizetype>(group.max, members) : members;
    }

    [[nodiscard]] bool full(const dots::Group& group) const {
        return !ConfigureModel::single(group) && group.max > 0 && picks(group) >= group.max;
    }

    [[nodiscard]] ftxui::Element progress(const dots::Group& group) const {
        if (ConfigureModel::single(group))
            return ftxui::emptyElement();

        const auto count = picks(group);
        auto label = group.max > 0 ? u"%1 of %2 picked"_s.arg(count).arg(capacity(group)) : u"%1 picked"_s.arg(count);
        ftxui::Decorator style = ftxui::dim;
        if (count < group.min) {
            label += u", pick %1 more"_s.arg(group.min - count);
            style = ftxui::color(ftxui::Color::Red);
        } else if (full(group)) {
            label += u", full"_s;
            style = ftxui::color(ftxui::Color::Yellow);
        }
        return ftxui::text(label.toStdString() + " ") | style;
    }

    // unpicked members of a full group are skipped; returns from when none is left
    [[nodiscard]] qsizetype nextMember(const dots::Group& group, qsizetype from, qsizetype delta) const {
        const auto maxed = full(group);
        for (auto i = from + delta; i >= 0 && i < group.members.size(); i += delta) {
            if (!maxed || m_model.picked(group.name, group.members.at(i).name))
                return i;
        }
        return from;
    }

    [[nodiscard]] ftxui::Element status(const dots::Group& group) const {
        const auto count = picks(group);
        const auto valid = count >= group.min && (group.max == 0 || count <= group.max);
        auto counter = ftxui::text(u"%1/%2"_s.arg(count).arg(capacity(group)).toStdString()) |
                       (valid ? ftxui::Decorator(ftxui::dim) : ftxui::color(ftxui::Color::Red));

        const auto fresh = std::ranges::any_of(group.members, [&](const dots::Component& member) {
            return m_model.isNew(group.name, member.name);
        });
        if (!fresh)
            return counter;
        return ftxui::hbox({
            ftxui::text(m_theme.badge + " ") | ftxui::color(ftxui::Color::Yellow),
            std::move(counter),
        });
    }

    [[nodiscard]] ftxui::Element menuRow(const QString& label, qsizetype index, ftxui::Element status) const {
        const auto selected = index == m_menu;
        auto name = ftxui::text(label.toStdString()) | ftxui::flex;
        if (selected)
            name = name | ftxui::color(m_theme.accent);
        auto line = cursorRow(m_theme, selected && !m_inPane,
            ftxui::hbox({ std::move(name), ftxui::text(" "), std::move(status), ftxui::text(" ") }));
        if (!m_inPane)
            return line;
        return selected ? line | ftxui::bold : line | ftxui::dim;
    }

    [[nodiscard]] ftxui::Element renderMenu() const {
        ftxui::Elements rows;
        const auto& groups = m_model.groups();
        for (qsizetype i = 0; i < groups.size(); i++)
            rows.push_back(menuRow(groups.at(i).displayName(), i, status(groups.at(i))));
        rows.push_back(separator(m_theme));
        rows.push_back(menuRow(u"Review"_s, groupCount(), ftxui::emptyElement()));
        rows.push_back(menuRow(u"Abort"_s, groupCount() + 1, ftxui::emptyElement()));
        return ftxui::vbox(std::move(rows));
    }

    [[nodiscard]] const std::string& marker(bool single, bool on) const {
        if (single)
            return on ? m_theme.radioOn : m_theme.radioOff;
        return on ? m_theme.checkOn : m_theme.checkOff;
    }

    [[nodiscard]] ftxui::Element renderPane() const {
        const auto* group = currentGroup();
        if (group == nullptr)
            return ftxui::emptyElement();

        ftxui::Elements rows;
        const auto limits = ConfigureModel::limits(*group);
        const auto single = ConfigureModel::single(*group);
        if (!limits.isEmpty() || !single)
            rows.push_back(ftxui::hbox({
                ftxui::text(" " + limits.toStdString()) | ftxui::dim,
                ftxui::filler(),
                progress(*group),
            }));
        const auto maxed = full(*group);
        for (qsizetype i = 0; i < group->members.size(); i++) {
            const auto& name = group->members.at(i).name;
            const auto on = m_model.picked(group->name, name);
            ftxui::Elements parts{
                ftxui::text(marker(single, on)) | (on ? ftxui::color(m_theme.accent) : ftxui::Decorator(ftxui::dim)),
                ftxui::text(name.toStdString()),
            };
            if (m_model.isNew(group->name, name))
                parts.push_back(ftxui::text(" (new)") | ftxui::color(ftxui::Color::Yellow));
            auto line = ftxui::hbox(std::move(parts));
            if (maxed && !on)
                line = line | ftxui::dim;
            rows.push_back(cursorRow(m_theme, m_inPane && i == m_member, std::move(line)));
        }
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
        m_member = std::max(qsizetype{ 0 }, nextMember(*group, -1, 1));
    }

    void activateMenu() {
        if (m_menu < groupCount()) {
            openPane();
        } else if (m_menu == groupCount()) {
            if (const auto problems = m_model.problems(); problems.isEmpty())
                call(m_options.review);
            else
                m_problems = problems;
        } else {
            call(m_options.abort);
        }
    }

    bool menuEvent(const ftxui::Event& event) {
        if (event == ftxui::Event::ArrowDown) {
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
            m_member = nextMember(*group, m_member, 1);
        } else if (event == ftxui::Event::ArrowUp) {
            m_member = nextMember(*group, m_member, -1);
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
