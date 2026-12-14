#include "tui/reviewview.hpp"

#include <qlist.h>
#include <qstringlist.h>

#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/terminal.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <utility>

using Qt::StringLiterals::operator""_s;

namespace caelestia::cli::tui {

namespace {

constexpr int k_minDecisionsWidth = 32;

struct Row {
    QString text;
    ftxui::Decorator style;
    std::function<void()> toggle;
};

QString mark(bool on) {
    return on ? u"[x] "_s : u"[ ] "_s;
}

int decisionsWidth() {
    return std::max(k_minDecisionsWidth, (ftxui::Terminal::Size().dimx - 2) * 2 / 5);
}

QStringList wrap(const QString& text, qsizetype width) {
    QStringList out;
    auto rest = text;
    while (rest.size() > width) {
        auto cut = rest.lastIndexOf(u' ', width);
        if (cut <= 0)
            cut = std::max(qsizetype{ 1 }, width);
        out << rest.left(cut);
        rest = rest.mid(cut).trimmed();
    }
    out << rest;
    return out;
}

ftxui::Decorator styleFor(ReviewSection::Kind kind) {
    switch (kind) {
    case ReviewSection::Kind::Add:
        return ftxui::color(ftxui::Color::Green);
    case ReviewSection::Kind::Remove:
        return ftxui::color(ftxui::Color::Red);
    case ReviewSection::Kind::Warning:
        return ftxui::color(ftxui::Color::Yellow);
    case ReviewSection::Kind::Plain:
        break;
    }
    return ftxui::nothing;
}

class ReviewView {
public:
    ReviewView(ReviewModel& model, const Theme& theme, ReviewViewOptions options)
        : m_model(model)
        , m_theme(theme)
        , m_options(std::move(options))
        , m_pane(decisionRows().isEmpty() ? Pane::Changes : Pane::Decisions)
        , m_inBar(rows(m_pane).isEmpty()) {}

    ftxui::Element render() {
        ftxui::Elements panes;
        panes.push_back(renderPane(Pane::Changes) | ftxui::flex);
        if (!decisionRows().isEmpty()) {
            panes.push_back(ftxui::separatorStyled(m_theme.border));
            panes.push_back(renderPane(Pane::Decisions) | ftxui::size(ftxui::WIDTH, ftxui::EQUAL, decisionsWidth()));
        }

        ftxui::Elements bar;
        const auto labels = barLabels();
        for (qsizetype i = 0; i < labels.size(); i++) {
            auto entry = ftxui::text(u" %1 "_s.arg(labels.at(i)).toStdString());
            if (m_inBar && i == m_bar)
                entry = entry | ftxui::inverted;
            bar.push_back(std::move(entry));
            bar.push_back(ftxui::text(" "));
        }

        auto frame = ftxui::vbox({
                         ftxui::text(" " + m_options.title.toStdString()) | ftxui::bold,
                         ftxui::separatorStyled(m_theme.border),
                         ftxui::hbox(std::move(panes)) | ftxui::flex,
                         ftxui::separatorStyled(m_theme.border),
                         ftxui::hbox(std::move(bar)) | ftxui::hcenter,
                     }) |
                     ftxui::borderStyled(m_theme.border);
        return ftxui::vbox({
            std::move(frame) | ftxui::flex,
            ftxui::text(" Up/Down move  Tab pane  Space toggle  Enter select  q abort") | ftxui::dim,
        });
    }

    bool onEvent(const ftxui::Event& event) {
        if (event == ftxui::Event::Character('q')) {
            call(m_options.abort);
            return true;
        }
        return m_inBar ? barEvent(event) : paneEvent(event);
    }

private:
    enum class Pane : quint8 {
        Changes,
        Decisions,
    };

    ReviewModel& m_model;
    Theme m_theme;
    ReviewViewOptions m_options;
    Pane m_pane;
    bool m_inBar;
    qsizetype m_changeCursor = 0;
    qsizetype m_decisionCursor = 0;
    qsizetype m_bar = 0;

    static void call(const std::function<void()>& fn) {
        if (fn)
            fn();
    }

    static void addLine(QList<Row>& out, const QString& text, qsizetype width, const std::function<void()>& toggle) {
        const auto chunks = wrap(text, width - 2);
        for (const auto& chunk : chunks)
            out << Row{ .text = u"  "_s + chunk, .style = ftxui::nothing, .toggle = toggle };
    }

    static void addSection(QList<Row>& out, const ReviewSection& section, qsizetype width) {
        out << Row{ .text = section.title, .style = ftxui::bold | styleFor(section.kind), .toggle = {} };
        for (const auto& line : section.lines)
            addLine(out, line, width, {});
    }

    [[nodiscard]] QStringList barLabels() const {
        return { m_model.nothingToDo() ? u"Close"_s : m_options.confirmLabel, u"Change components"_s, u"Abort"_s };
    }

    // only the removable packages section can match the removable list
    [[nodiscard]] bool toggles(const ReviewSection& section) const { return section.lines == m_model.removable(); }

    [[nodiscard]] bool decides(const ReviewSection& section) const {
        return toggles(section) || section.kind == ReviewSection::Kind::Warning;
    }

    [[nodiscard]] qsizetype& cursor(Pane pane) { return pane == Pane::Changes ? m_changeCursor : m_decisionCursor; }

    [[nodiscard]] QList<Row> rows(Pane pane) const {
        if (pane == Pane::Decisions)
            return decisionRows();
        const qsizetype width = ftxui::Terminal::Size().dimx - 2;
        return changeRows(decisionRows().isEmpty() ? width : width - decisionsWidth() - 1);
    }

    [[nodiscard]] QList<Row> changeRows(qsizetype width) const {
        QList<Row> out;
        const auto sections = m_model.sections();
        for (const auto& section : sections) {
            if (!decides(section))
                addSection(out, section, width);
        }
        return out;
    }

    [[nodiscard]] QList<Row> decisionRows() const {
        QList<Row> out;
        const auto sections = m_model.sections();
        for (const auto& section : sections) {
            if (!toggles(section))
                continue;
            out << Row{ .text = section.title, .style = ftxui::bold | styleFor(section.kind), .toggle = {} };
            for (const auto& line : section.lines)
                addLine(out, mark(m_model.removing(line)) + line, decisionsWidth(), [this, line] {
                    m_model.toggleRemoval(line);
                });
        }

        if (m_model.offersBackup() || m_model.offersLegacyClear())
            out << Row{ .text = u"Options"_s, .style = ftxui::bold, .toggle = {} };
        if (m_model.offersBackup())
            addLine(out, mark(m_model.backup()) + u"Back up the current config"_s, decisionsWidth(), [this] {
                m_model.toggleBackup();
            });
        if (m_model.offersLegacyClear())
            addLine(out, mark(m_model.clearLegacy()) + u"Clear the legacy install"_s, decisionsWidth(), [this] {
                m_model.toggleClearLegacy();
            });

        for (const auto& section : sections) {
            if (section.kind == ReviewSection::Kind::Warning)
                addSection(out, section, decisionsWidth());
        }
        return out;
    }

    [[nodiscard]] ftxui::Element renderPane(Pane pane) {
        const auto list = rows(pane);
        auto& current = cursor(pane);
        current = std::clamp(current, qsizetype{ 0 }, std::max(qsizetype{ 0 }, list.size() - 1));

        ftxui::Elements body;
        for (qsizetype i = 0; i < list.size(); i++) {
            const auto& row = list.at(i);
            auto line = ftxui::text(row.text.toStdString()) | row.style;
            if (i == current) {
                line = line | ftxui::focus;
                if (!m_inBar && pane == m_pane)
                    line = line | ftxui::inverted;
            }
            body.push_back(std::move(line));
        }
        return ftxui::vbox(std::move(body)) | scrollable(m_theme);
    }

    void show(Pane pane) {
        if (!rows(pane).isEmpty())
            m_pane = pane;
    }

    bool paneEvent(const ftxui::Event& event) {
        const auto list = rows(m_pane);
        auto& current = cursor(m_pane);
        if (event == ftxui::Event::Tab) {
            show(m_pane == Pane::Changes ? Pane::Decisions : Pane::Changes);
        } else if (event == ftxui::Event::ArrowLeft) {
            show(Pane::Changes);
        } else if (event == ftxui::Event::ArrowRight) {
            show(Pane::Decisions);
        } else if (event == ftxui::Event::ArrowDown) {
            if (current + 1 < list.size())
                current++;
            else
                m_inBar = true;
        } else if (event == ftxui::Event::ArrowUp) {
            current = std::max(qsizetype{ 0 }, current - 1);
        } else if (event == ftxui::Event::Character(' ') || event == ftxui::Event::Return) {
            if (current < list.size())
                call(list.at(current).toggle);
        } else {
            return false;
        }
        return true;
    }

    bool barEvent(const ftxui::Event& event) {
        if (event == ftxui::Event::ArrowUp) {
            m_inBar = rows(m_pane).isEmpty();
        } else if (event == ftxui::Event::ArrowLeft) {
            m_bar = std::max(qsizetype{ 0 }, m_bar - 1);
        } else if (event == ftxui::Event::ArrowRight) {
            m_bar = std::min(qsizetype{ 2 }, m_bar + 1);
        } else if (event == ftxui::Event::Return) {
            const std::array actions = { m_options.confirm, m_options.changeComponents, m_options.abort };
            call(actions.at(static_cast<size_t>(m_bar)));
        } else {
            return event == ftxui::Event::ArrowDown;
        }
        return true;
    }
};

} // namespace

ftxui::Component reviewView(ReviewModel& model, const Theme& theme, ReviewViewOptions options) {
    const auto view = std::make_shared<ReviewView>(model, theme, std::move(options));
    return ftxui::CatchEvent(ftxui::Renderer([view] {
        return view->render();
    }),
        [view](const ftxui::Event& event) {
            return view->onEvent(event);
        });
}

} // namespace caelestia::cli::tui
