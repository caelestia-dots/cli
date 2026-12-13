#include "tui/reviewview.hpp"

#include <qlist.h>

#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <utility>

using Qt::StringLiterals::operator""_s;

namespace caelestia::cli::tui {

namespace {

struct Row {
    QString text;
    ftxui::Decorator style;
    std::function<void()> toggle;
};

QString mark(bool on) {
    return on ? u"[x] "_s : u"[ ] "_s;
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
        , m_zone(rows().isEmpty() ? Zone::Bar : Zone::Body) {}

    ftxui::Element render() {
        const auto list = rows();
        m_cursor = std::clamp(m_cursor, qsizetype{ 0 }, std::max(qsizetype{ 0 }, list.size() - 1));

        ftxui::Elements body;
        for (qsizetype i = 0; i < list.size(); i++) {
            const auto& row = list.at(i);
            auto line = ftxui::text(row.text.toStdString()) | row.style;
            if (m_zone == Zone::Body && i == m_cursor)
                line = line | ftxui::inverted | ftxui::focus;
            body.push_back(std::move(line));
        }

        ftxui::Elements bar;
        const auto labels = barLabels();
        for (qsizetype i = 0; i < labels.size(); i++) {
            auto entry = ftxui::text(u" %1 "_s.arg(labels.at(i)).toStdString());
            if (m_zone == Zone::Bar && i == m_bar)
                entry = entry | ftxui::inverted;
            bar.push_back(std::move(entry));
            bar.push_back(ftxui::text(" "));
        }

        auto frame = ftxui::vbox({
                         ftxui::text(" " + m_options.title.toStdString()) | ftxui::bold,
                         ftxui::separatorStyled(m_theme.border),
                         ftxui::vbox(std::move(body)) | scrollable(m_theme) | ftxui::flex,
                         ftxui::separatorStyled(m_theme.border),
                         ftxui::hbox(std::move(bar)) | ftxui::hcenter,
                     }) |
                     ftxui::borderStyled(m_theme.border);
        return ftxui::vbox({
            std::move(frame) | ftxui::flex,
            ftxui::text(" Up/Down move  Space toggle  Enter select  q abort") | ftxui::dim,
        });
    }

    bool onEvent(const ftxui::Event& event) {
        if (event == ftxui::Event::Character('q')) {
            call(m_options.abort);
            return true;
        }
        if (m_zone == Zone::Body)
            return bodyEvent(event);
        return barEvent(event);
    }

private:
    enum class Zone : quint8 {
        Body,
        Bar,
    };

    ReviewModel& m_model;
    Theme m_theme;
    ReviewViewOptions m_options;
    Zone m_zone;
    qsizetype m_cursor = 0;
    qsizetype m_bar = 0;

    static void call(const std::function<void()>& fn) {
        if (fn)
            fn();
    }

    [[nodiscard]] QStringList barLabels() const {
        return { m_model.nothingToDo() ? u"Close"_s : m_options.confirmLabel, u"Change components"_s, u"Abort"_s };
    }

    [[nodiscard]] QList<Row> rows() const {
        QList<Row> out;
        const auto removable = m_model.removable();
        const auto sections = m_model.sections();
        for (const auto& section : sections) {
            out << Row{ .text = section.title, .style = ftxui::bold | styleFor(section.kind), .toggle = {} };
            // only the removable packages section can match the removable list
            const bool toggles = section.lines == removable;
            for (const auto& line : section.lines) {
                if (toggles)
                    out << Row{
                        .text = u"  "_s + mark(m_model.removing(line)) + line,
                        .style = ftxui::nothing,
                        .toggle =
                            [this, line] {
                                m_model.toggleRemoval(line);
                            },
                    };
                else
                    out << Row{ .text = u"  "_s + line, .style = ftxui::nothing, .toggle = {} };
            }
        }

        if (m_model.offersBackup() || m_model.offersLegacyClear())
            out << Row{ .text = u"Options"_s, .style = ftxui::bold, .toggle = {} };
        if (m_model.offersBackup())
            out << Row{
                .text = u"  "_s + mark(m_model.backup()) + u"Back up the current config"_s,
                .style = ftxui::nothing,
                .toggle =
                    [this] {
                        m_model.toggleBackup();
                    },
            };
        if (m_model.offersLegacyClear())
            out << Row{
                .text = u"  "_s + mark(m_model.clearLegacy()) + u"Clear the legacy install"_s,
                .style = ftxui::nothing,
                .toggle =
                    [this] {
                        m_model.toggleClearLegacy();
                    },
            };
        return out;
    }

    bool bodyEvent(const ftxui::Event& event) {
        const auto list = rows();
        if (event == ftxui::Event::ArrowDown) {
            if (m_cursor + 1 < list.size())
                m_cursor++;
            else
                m_zone = Zone::Bar;
            return true;
        }
        if (event == ftxui::Event::ArrowUp) {
            m_cursor = std::max(qsizetype{ 0 }, m_cursor - 1);
            return true;
        }
        if (event == ftxui::Event::Character(' ') || event == ftxui::Event::Return) {
            if (m_cursor < list.size())
                call(list.at(m_cursor).toggle);
            return true;
        }
        return false;
    }

    bool barEvent(const ftxui::Event& event) {
        if (event == ftxui::Event::ArrowDown)
            return true;
        if (event == ftxui::Event::ArrowUp) {
            const auto count = rows().size();
            if (count > 0) {
                m_zone = Zone::Body;
                m_cursor = count - 1;
            }
            return true;
        }
        if (event == ftxui::Event::ArrowLeft) {
            m_bar = std::max(qsizetype{ 0 }, m_bar - 1);
            return true;
        }
        if (event == ftxui::Event::ArrowRight) {
            m_bar = std::min(qsizetype{ 2 }, m_bar + 1);
            return true;
        }
        if (event == ftxui::Event::Return) {
            const std::array actions = { m_options.confirm, m_options.changeComponents, m_options.abort };
            call(actions.at(static_cast<size_t>(m_bar)));
            return true;
        }
        return false;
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
