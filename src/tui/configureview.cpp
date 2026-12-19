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
        , m_options(std::move(options))
        , m_focus(m_model.groups().isEmpty() ? Focus::Actions : Focus::Groups) {}

    ftxui::Element render() {
        const auto problems = m_model.problems();
        auto footer = problems.isEmpty()
                          ? hints(keys())
                          : ftxui::text(" " + problems.join(u"; "_s).toStdString()) | ftxui::color(ftxui::Color::Red);

        const auto* group = currentGroup();
        const auto items = group != nullptr ? group->displayName().toStdString() : "Items";
        auto body = ftxui::hbox({
            ftxui::vbox({
                pane(m_theme, 1, "Groups", m_focus == Focus::Groups, renderGroups()) | ftxui::flex,
                pane(m_theme, 3, "Actions", m_focus == Focus::Actions, renderActions()),
            }) | ftxui::size(ftxui::WIDTH, ftxui::EQUAL, k_menuWidth + 2),
            pane(m_theme, 2, items, m_focus == Focus::Items, renderItems()) | ftxui::flex,
        });
        auto view = page(m_theme, m_options.title, Step::Configure, std::move(body), std::move(footer));
        if (m_problems.isEmpty())
            return view;
        return ftxui::dbox({
            std::move(view),
            popup(m_theme, "Cannot review yet", m_problems, { { "Enter", "dismiss" } }),
        });
    }

    bool onEvent(ftxui::Event event) {
        if (!m_problems.isEmpty()) {
            if (event == ftxui::Event::Return || event == ftxui::Event::Escape || event == ftxui::Event::Character(' '))
                m_problems.clear();
            return true;
        }
        if (event.is_mouse())
            return mouseEvent(event.mouse());
        if (event == ftxui::Event::Character('q')) {
            call(m_options.abort);
            return true;
        }
        if (event == ftxui::Event::Character('1')) {
            focus(Focus::Groups);
            return true;
        }
        if (event == ftxui::Event::Character('2')) {
            focus(Focus::Items);
            return true;
        }
        if (event == ftxui::Event::Character('3')) {
            focus(Focus::Actions);
            return true;
        }
        if (event == ftxui::Event::ArrowRight) {
            step(1);
            return true;
        }
        if (event == ftxui::Event::ArrowLeft) {
            step(-1);
            return true;
        }
        switch (m_focus) {
        case Focus::Items:
            return itemsEvent(event);
        case Focus::Groups:
            return groupsEvent(event);
        case Focus::Actions:
            return actionsEvent(event);
        }
        return false;
    }

private:
    enum class Focus : quint8 {
        Groups,
        Items,
        Actions,
    };

    ConfigureModel& m_model;
    Theme m_theme;
    ConfigureViewOptions m_options;
    Focus m_focus;
    qsizetype m_group = 0;
    qsizetype m_action = 0;
    qsizetype m_member = 0;
    QStringList m_problems;
    ScrollState m_groupScroll;
    ScrollState m_itemScroll;
    ScrollState m_actionScroll;
    ClickTracker m_clicks;

    [[nodiscard]] Hints keys() const {
        if (m_focus == Focus::Items) {
            Hints items{
                { "Up/Down", "move" },
                { "Space", "toggle" },
            };
            const auto* group = currentGroup();
            if (group != nullptr && !m_model.defaultMember(group->name).isEmpty())
                items.emplace_back("d", "default");
            items.emplace_back("Left/Right/1-3", "pane");
            items.emplace_back("q", "abort");
            return items;
        }
        return {
            { "Up/Down", "move" },
            { "Enter", m_focus == Focus::Groups ? "open" : "select" },
            { "Left/Right/1-3", "pane" },
            { "q", "abort" },
        };
    }

    [[nodiscard]] qsizetype groupCount() const { return m_model.groups().size(); }

    [[nodiscard]] const dots::Group* currentGroup() const {
        return m_group < groupCount() ? &m_model.groups().at(m_group) : nullptr;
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

    [[nodiscard]] bool selectable(const dots::Group& group, qsizetype member) const {
        return !full(group) || m_model.picked(group.name, group.members.at(member).name);
    }

    // rows above the members in the items pane
    [[nodiscard]] static qsizetype headerRows(const dots::Group& group) {
        return ConfigureModel::limits(group).isEmpty() && ConfigureModel::single(group) ? 0 : 1;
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
        for (auto i = from + delta; i >= 0 && i < group.members.size(); i += delta) {
            if (selectable(group, i))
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

    [[nodiscard]] ftxui::Element menuRow(
        const QString& label, bool selected, bool focused, ftxui::Element status) const {
        auto name = ftxui::text(label.toStdString()) | ftxui::flex;
        if (selected)
            name = name | ftxui::color(m_theme.accent);
        return cursorRow(m_theme, selected && focused,
            ftxui::hbox({ std::move(name), ftxui::text(" "), std::move(status), ftxui::text(" ") }));
    }

    [[nodiscard]] ftxui::Element renderGroups() {
        ftxui::Elements rows;
        const auto& groups = m_model.groups();
        for (qsizetype i = 0; i < groups.size(); i++)
            rows.push_back(
                menuRow(groups.at(i).displayName(), i == m_group, m_focus == Focus::Groups, status(groups.at(i))));
        return ftxui::vbox(std::move(rows)) | scrollable(m_theme, m_groupScroll);
    }

    [[nodiscard]] ftxui::Element renderActions() {
        const auto focused = m_focus == Focus::Actions;
        return ftxui::vbox({
                   menuRow(u"Review"_s, focused && m_action == 0, focused, ftxui::emptyElement()),
                   cursorRow(m_theme, focused && m_action == 1, ftxui::text("Abort") | ftxui::color(ftxui::Color::Red),
                       ftxui::Color::Red),
               }) |
               scrollable(m_theme, m_actionScroll);
    }

    [[nodiscard]] const std::string& marker(bool single, bool on) const {
        if (single)
            return on ? m_theme.radioOn : m_theme.radioOff;
        return on ? m_theme.checkOn : m_theme.checkOff;
    }

    [[nodiscard]] ftxui::Element renderItems() {
        const auto* group = currentGroup();
        if (group == nullptr)
            return ftxui::emptyElement();

        ftxui::Elements rows;
        const auto single = ConfigureModel::single(*group);
        if (headerRows(*group) > 0)
            rows.push_back(ftxui::hbox({
                ftxui::text(" " + ConfigureModel::limits(*group).toStdString()) | ftxui::dim,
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
            if (m_model.defaultMember(group->name) == name)
                parts.push_back(ftxui::text(" (default)") | ftxui::color(m_theme.accent));
            auto line = ftxui::hbox(std::move(parts));
            if (maxed && !on)
                line = line | ftxui::dim;
            rows.push_back(cursorRow(m_theme, m_focus == Focus::Items && i == m_member, std::move(line)));
        }
        return ftxui::vbox(std::move(rows)) | scrollable(m_theme, m_itemScroll);
    }

    static void call(const std::function<void()>& fn) {
        if (fn)
            fn();
    }

    bool focus(Focus pane) {
        if (pane == Focus::Items) {
            const auto* group = currentGroup();
            if (group == nullptr || group->members.isEmpty())
                return false;
            selectMember(*group, std::max(qsizetype{ 0 }, nextMember(*group, -1, 1)));
        }
        m_focus = pane;
        return true;
    }

    // moves to the nearest pane in that direction that can take focus, wrapping
    void step(int delta) {
        constexpr int k_panes = 3;
        for (int i = 1; i < k_panes; i++) {
            const auto pane = (static_cast<int>(m_focus) + delta * i + k_panes) % k_panes;
            if (focus(static_cast<Focus>(pane)))
                return;
        }
    }

    void selectGroup(qsizetype group) {
        if (group != m_group)
            m_itemScroll.reveal(0);
        m_group = group;
    }

    void selectMember(const dots::Group& group, qsizetype member) {
        m_member = member;
        m_itemScroll.reveal(member + headerRows(group));
    }

    void activateAction() {
        if (m_action == 1)
            call(m_options.abort);
        else if (const auto problems = m_model.problems(); problems.isEmpty())
            call(m_options.review);
        else
            m_problems = problems;
    }

    bool groupsEvent(const ftxui::Event& event) {
        if (event == ftxui::Event::ArrowDown) {
            selectGroup(std::min(m_group + 1, std::max(qsizetype{ 0 }, groupCount() - 1)));
            m_groupScroll.reveal(m_group);
        } else if (event == ftxui::Event::ArrowUp) {
            selectGroup(std::max(qsizetype{ 0 }, m_group - 1));
            m_groupScroll.reveal(m_group);
        } else if (event == ftxui::Event::Return) {
            focus(Focus::Items);
        } else {
            return false;
        }
        return true;
    }

    bool actionsEvent(const ftxui::Event& event) {
        if (event == ftxui::Event::ArrowDown) {
            m_action = 1;
        } else if (event == ftxui::Event::ArrowUp) {
            m_action = 0;
        } else if (event == ftxui::Event::Return) {
            activateAction();
        } else {
            return false;
        }
        return true;
    }

    bool itemsEvent(const ftxui::Event& event) {
        const auto* group = currentGroup();
        if (event == ftxui::Event::Escape) {
            m_focus = Focus::Groups;
        } else if (event == ftxui::Event::ArrowDown) {
            selectMember(*group, nextMember(*group, m_member, 1));
        } else if (event == ftxui::Event::ArrowUp) {
            selectMember(*group, nextMember(*group, m_member, -1));
        } else if (event == ftxui::Event::Character(' ') || event == ftxui::Event::Return) {
            m_model.toggle(group->name, group->members.at(m_member).name);
        } else if (event == ftxui::Event::Character('d')) {
            m_model.setDefault(group->name, group->members.at(m_member).name);
        } else {
            return false;
        }
        return true;
    }

    bool mouseEvent(const ftxui::Mouse& mouse) {
        if (m_groupScroll.wheel(mouse) || m_itemScroll.wheel(mouse) || m_actionScroll.wheel(mouse))
            return true;
        const auto click = m_clicks.classify(mouse);
        if (click == Click::None)
            return false;
        if (const auto group = m_groupScroll.rowAt(mouse))
            clickGroup(*group, click);
        else if (const auto item = m_itemScroll.rowAt(mouse))
            clickItem(*item, click);
        else if (const auto action = m_actionScroll.rowAt(mouse))
            clickAction(*action, click);
        else
            return false;
        return true;
    }

    void clickGroup(qsizetype row, Click click) {
        const auto hit = row < groupCount();
        if (groupCount() == 0 || (click == Click::Double && !hit))
            return;
        selectGroup(std::min(row, groupCount() - 1));
        m_focus = Focus::Groups;
        if (click == Click::Double)
            focus(Focus::Items);
    }

    void clickItem(qsizetype row, Click click) {
        const auto* group = currentGroup();
        if (group == nullptr)
            return;
        const auto member = row - headerRows(*group);
        const auto accepts = [&](qsizetype i) {
            return selectable(*group, i);
        };
        const auto hit = member >= 0 && member < group->members.size() && accepts(member);
        if (click == Click::Double && !hit)
            return;
        const auto target = nearestSelectable(member, group->members.size(), accepts);
        if (target < 0)
            return;
        m_focus = Focus::Items;
        m_member = target;
        if (click == Click::Double)
            m_model.toggle(group->name, group->members.at(target).name);
    }

    void clickAction(qsizetype row, Click click) {
        if (row > 1)
            return;
        m_focus = Focus::Actions;
        m_action = row;
        if (click == Click::Double)
            activateAction();
    }
};

} // namespace

ftxui::Component configureView(ConfigureModel& model, const Theme& theme, ConfigureViewOptions options) {
    const auto view = std::make_shared<ConfigureView>(model, theme, std::move(options));
    return ftxui::CatchEvent(ftxui::Renderer([view] {
        return view->render();
    }),
        [view](ftxui::Event event) {
            return view->onEvent(std::move(event));
        });
}

} // namespace caelestia::cli::tui
