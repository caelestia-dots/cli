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
constexpr int k_panes = 3;
constexpr int k_barNumber = 2;

struct Row {
    QString gutter;
    QString text;
    ftxui::Decorator gutterStyle;
    ftxui::Decorator style;
    std::function<void()> toggle;
    bool selectable = true;
    QString note = {};
    bool noteAtEnd = true; // Otherwise right after the text
};

constexpr qsizetype k_noteGap = 4;

qsizetype nearestRow(const QList<Row>& rows, qsizetype from) {
    return nearestSelectable(from, rows.size(), [&rows](qsizetype i) {
        return rows.at(i).selectable;
    });
}

qsizetype nextSelectable(const QList<Row>& rows, qsizetype from, qsizetype delta) {
    for (auto i = from + delta; i >= 0 && i < rows.size(); i += delta) {
        if (rows.at(i).selectable)
            return i;
    }
    return -1;
}

void settle(const QList<Row>& rows, qsizetype& current) {
    current = std::clamp(current, qsizetype{ 0 }, std::max(qsizetype{ 0 }, rows.size() - 1));
    if (rows.isEmpty() || rows.at(current).selectable)
        return;
    const auto below = nextSelectable(rows, current, 1);
    current = below >= 0 ? below : std::max(qsizetype{ 0 }, nextSelectable(rows, current, -1));
}

int decisionsWidth() {
    return std::max(k_minDecisionsWidth, (ftxui::Terminal::Size().dimx - 4) * 9 / 20);
}

QStringList wrap(const QString& text, qsizetype available) {
    const auto width = std::max(qsizetype{ 1 }, available);
    QStringList out;
    auto rest = text;
    while (rest.size() > width) {
        auto cut = rest.lastIndexOf(u' ', width);
        if (cut <= 0)
            cut = width;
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
    case ReviewSection::Kind::Modify:
    case ReviewSection::Kind::Warning:
        return ftxui::color(ftxui::Color::Yellow);
    case ReviewSection::Kind::Plain:
        break;
    }
    return ftxui::nothing;
}

QString sign(ReviewSection::Kind kind) {
    switch (kind) {
    case ReviewSection::Kind::Add:
        return u"+ "_s;
    case ReviewSection::Kind::Modify:
        return u"M "_s;
    case ReviewSection::Kind::Remove:
        return u"- "_s;
    case ReviewSection::Kind::Warning:
        return u"! "_s;
    case ReviewSection::Kind::Plain:
        break;
    }
    return u"  "_s;
}

class ReviewView {
public:
    ReviewView(ReviewModel& model, Theme theme, ReviewViewOptions options)
        : m_model(model)
        , m_theme(std::move(theme))
        , m_options(std::move(options))
        , m_pane(decisionRows().isEmpty() ? Pane::Changes : Pane::Decisions)
        , m_inBar(rows(m_pane).isEmpty()) {}

    ftxui::Element render() {
        ftxui::Elements bar;
        const auto labels = barLabels();
        const std::array<ftxui::Color, 3> colors = { ftxui::Color::Green, ftxui::Color::Default, ftxui::Color::Red };
        for (qsizetype i = 0; i < labels.size(); i++) {
            const auto color = colors.at(static_cast<size_t>(i));
            bar.push_back(
                cursorRow(m_theme, m_inBar && i == m_bar, ftxui::text(labels.at(i).toStdString()) | ftxui::color(color),
                    color == ftxui::Color::Default ? m_theme.accent : color));
        }

        ftxui::Elements side;
        if (decisionRows().isEmpty())
            side.push_back(ftxui::filler());
        else
            side.push_back(
                pane(m_theme, 2, "Decisions", active(Pane::Decisions), renderPane(Pane::Decisions)) | ftxui::flex);
        side.push_back(
            pane(m_theme, 3, "Actions", m_inBar, ftxui::vbox(std::move(bar)) | scrollable(m_theme, m_barScroll)));

        auto body = ftxui::hbox({
            pane(m_theme, 1, "Changes", active(Pane::Changes), renderPane(Pane::Changes)) | ftxui::flex,
            ftxui::vbox(std::move(side)) | ftxui::size(ftxui::WIDTH, ftxui::EQUAL, decisionsWidth() + 2),
        });
        auto footer = hints(m_inBar ? Hints{
                                          { "Up/Down", "move" },
                                          { "Enter", "select" },
                                          { "Left/Right/1-3", "pane" },
                                          { "q", "abort" },
                                      }
                                    : Hints{
                                          { "Up/Down", "move" },
                                          { "Space", "toggle" },
                                          { "Left/Right/1-3", "pane" },
                                          { "q", "abort" },
                                      });
        return page(m_theme, m_options.title, Step::Review, std::move(body), std::move(footer));
    }

    bool onEvent(ftxui::Event event) {
        if (event.is_mouse())
            return mouseEvent(event.mouse());
        if (event == ftxui::Event::Character('q')) {
            call(m_options.abort);
            return true;
        }
        for (int pane = 0; pane < k_panes; pane++) {
            if (event == ftxui::Event::Character(static_cast<char>('1' + pane))) {
                focus(pane);
                return true;
            }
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
    ScrollState m_changeScroll;
    ScrollState m_decisionScroll;
    ScrollState m_barScroll;
    ClickTracker m_clicks;

    static void call(const std::function<void()>& fn) {
        if (fn)
            fn();
    }

    // Drops trailing " · " details until the note fits
    static QString fitNote(QString note, qsizetype room) {
        while (note.size() > room) {
            const auto cut = note.lastIndexOf(u" · "_s);
            if (cut < 0)
                break;
            note.truncate(cut);
        }
        return note;
    }

    // width is the pane width, one column of which is the cursor
    static void addLine(QList<Row>& out, const Row& first, qsizetype width) {
        const auto available = width - 1 - first.gutter.size();
        const auto room = available - first.text.size() - 1;
        const auto note = fitNote(first.note, room);
        const bool beside = note.size() <= room;
        const auto chunks = wrap(first.text, available);
        for (const auto& chunk : chunks) {
            auto row = first;
            row.text = chunk;
            row.note = beside ? note : QString();
            if (&chunk != &chunks.constFirst())
                continuation(row);
            out << row;
        }
        if (!beside && !note.isEmpty()) {
            auto row = first;
            row.text.clear();
            continuation(row);
            row.note = note.left(available);
            out << row;
        }
    }

    static void continuation(Row& row) {
        row.gutter.fill(u' ');
        row.selectable = false;
        row.note.clear();
    }

    static Row heading(const QString& title, const ftxui::Decorator& style) {
        return {
            .gutter = {},
            .text = title,
            .gutterStyle = ftxui::nothing,
            .style = ftxui::bold | style,
            .toggle = {},
            .selectable = false,
        };
    }

    static void addHeading(QList<Row>& out, const QString& title, const ftxui::Decorator& style) {
        if (!out.isEmpty())
            out << heading({}, ftxui::nothing);
        out << heading(title, style);
    }

    static void addSection(QList<Row>& out, const ReviewSection& section, qsizetype width) {
        addHeading(out, section.title, styleFor(section.kind));
        qsizetype longest = 0;
        for (const auto& line : section.lines)
            longest = std::max(longest, line.size());

        for (qsizetype i = 0; i < section.lines.size(); i++) {
            const auto kind = section.lineKinds.value(i, section.kind);
            const auto note = section.notes.value(i);
            const auto marker = note.isEmpty() ? QString() : u"("_s + note + u")"_s;
            const auto aligned = longest + k_noteGap + marker.size() < width - 1 - sign(kind).size();
            addLine(out,
                {
                    .gutter = sign(kind),
                    .text = aligned && !marker.isEmpty() ? section.lines.at(i).leftJustified(longest + k_noteGap - 1)
                                                         : section.lines.at(i),
                    .gutterStyle = styleFor(kind),
                    .style = ftxui::nothing,
                    .toggle = {},
                    .note = marker,
                    .noteAtEnd = false,
                },
                width);
        }
    }

    void addCheck(QList<Row>& out, bool on, const ftxui::Decorator& onStyle, const QString& text,
        std::function<void()> toggle, const QString& note = {}) const {
        addLine(out,
            {
                .gutter = QString::fromStdString(on ? m_theme.checkOn : m_theme.checkOff),
                .text = text,
                .gutterStyle = on ? onStyle : ftxui::Decorator(ftxui::dim),
                .style = ftxui::nothing,
                .toggle = std::move(toggle),
                .note = note,
            },
            decisionsWidth());
    }

    [[nodiscard]] QStringList barLabels() const {
        return { m_model.nothingToDo() ? u"Close"_s : m_options.confirmLabel, u"Change components"_s, u"Abort"_s };
    }

    [[nodiscard]] static bool toggles(const ReviewSection& section) {
        return section.toggle != ReviewSection::Toggle::None;
    }

    [[nodiscard]] static bool decides(const ReviewSection& section) {
        return toggles(section) || section.kind == ReviewSection::Kind::Warning;
    }

    [[nodiscard]] bool checked(ReviewSection::Toggle toggle, const QString& line) const {
        return toggle == ReviewSection::Toggle::Removal ? m_model.removing(line) : m_model.overwriting(line);
    }

    void flip(ReviewSection::Toggle toggle, const QString& line) const {
        if (toggle == ReviewSection::Toggle::Removal)
            m_model.toggleRemoval(line);
        else
            m_model.toggleOverwrite(line);
    }

    [[nodiscard]] qsizetype& cursor(Pane pane) { return pane == Pane::Changes ? m_changeCursor : m_decisionCursor; }

    [[nodiscard]] ScrollState& scroll(Pane pane) { return pane == Pane::Changes ? m_changeScroll : m_decisionScroll; }

    [[nodiscard]] QList<Row> rows(Pane pane) const {
        if (pane == Pane::Decisions)
            return decisionRows();
        return changeRows(ftxui::Terminal::Size().dimx - decisionsWidth() - 4);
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
            addHeading(out, section.title, styleFor(section.kind));
            if (section.toggle == ReviewSection::Toggle::Overwrite)
                addLine(out,
                    {
                        .gutter = u"  "_s,
                        .text = u"unticked are written as .new"_s,
                        .gutterStyle = ftxui::nothing,
                        .style = ftxui::dim,
                        .toggle = {},
                        .selectable = false,
                    },
                    decisionsWidth());
            for (qsizetype i = 0; i < section.lines.size(); i++) {
                const auto& line = section.lines.at(i);
                addCheck(
                    out, checked(section.toggle, line), styleFor(section.kind), line,
                    [this, toggle = section.toggle, line] {
                        flip(toggle, line);
                    },
                    section.notes.value(i));
            }
        }

        const auto accent = ftxui::color(m_theme.accent);
        if (m_model.offersUpgrade() || m_model.offersFlatpakUpgrade() || m_model.offersBackup()) {
            addHeading(out, u"Options"_s, ftxui::nothing);
            if (m_model.offersUpgrade())
                addCheck(out, m_model.upgrade(), accent, u"Upgrade system packages"_s, [this] {
                    m_model.toggleUpgrade();
                });
            if (m_model.offersFlatpakUpgrade())
                addCheck(out, m_model.flatpakUpgrade(), accent, u"Upgrade Flatpak packages"_s, [this] {
                    m_model.toggleFlatpakUpgrade();
                });
            if (m_model.offersBackup())
                addCheck(out, m_model.backup(), accent, u"Back up files that will be overwritten"_s, [this] {
                    m_model.toggleBackup();
                });
        }

        for (const auto& section : sections) {
            if (section.kind == ReviewSection::Kind::Warning && !toggles(section))
                addSection(out, section, decisionsWidth());
        }
        return out;
    }

    [[nodiscard]] ftxui::Element renderPane(Pane pane) {
        const auto list = rows(pane);
        auto& current = cursor(pane);
        settle(list, current);

        ftxui::Elements body;
        for (qsizetype i = 0; i < list.size(); i++) {
            const auto& row = list.at(i);
            body.push_back(cursorRow(m_theme, i == current && active(pane),
                ftxui::hbox({
                    ftxui::text(row.gutter.toStdString()) | row.gutterStyle,
                    ftxui::text(row.text.toStdString()) | row.style,
                    row.noteAtEnd ? ftxui::filler() : ftxui::text(row.note.isEmpty() ? "" : " "),
                    ftxui::text(row.note.toStdString()) | ftxui::dim,
                })));
        }
        return ftxui::vbox(std::move(body)) | scrollable(m_theme, scroll(pane));
    }

    [[nodiscard]] bool active(Pane pane) const { return !m_inBar && pane == m_pane; }

    bool focus(int number) {
        if (number == k_barNumber) {
            m_inBar = true;
            return true;
        }
        const auto pane = number == 0 ? Pane::Changes : Pane::Decisions;
        if (rows(pane).isEmpty())
            return false;
        m_pane = pane;
        m_inBar = false;
        return true;
    }

    // moves to the nearest pane in that direction that can take focus, wrapping
    void step(int delta) {
        const auto current = m_inBar ? k_barNumber : static_cast<int>(m_pane);
        for (int i = 1; i < k_panes; i++) {
            if (focus((current + delta * i + k_panes) % k_panes))
                return;
        }
    }

    bool paneEvent(const ftxui::Event& event) {
        const auto list = rows(m_pane);
        auto& current = cursor(m_pane);
        settle(list, current);
        if (event == ftxui::Event::Tab) {
            focus(m_pane == Pane::Changes ? 1 : 0);
        } else if (event == ftxui::Event::ArrowLeft) {
            step(-1);
        } else if (event == ftxui::Event::ArrowRight) {
            step(1);
        } else if (event == ftxui::Event::ArrowDown) {
            if (const auto below = nextSelectable(list, current, 1); below >= 0)
                current = below;
            scroll(m_pane).reveal(current);
        } else if (event == ftxui::Event::ArrowUp) {
            if (const auto above = nextSelectable(list, current, -1); above >= 0)
                current = above;
            scroll(m_pane).reveal(current);
        } else if (event == ftxui::Event::Character(' ') || event == ftxui::Event::Return) {
            if (current < list.size())
                call(list.at(current).toggle);
        } else {
            return false;
        }
        return true;
    }

    bool barEvent(const ftxui::Event& event) {
        if (event == ftxui::Event::ArrowLeft) {
            step(-1);
        } else if (event == ftxui::Event::ArrowRight) {
            step(1);
        } else if (event == ftxui::Event::ArrowUp) {
            m_bar = std::max(qsizetype{ 0 }, m_bar - 1);
        } else if (event == ftxui::Event::ArrowDown) {
            m_bar = std::min(qsizetype{ 2 }, m_bar + 1);
        } else if (event == ftxui::Event::Return) {
            activateBar();
        } else {
            return false;
        }
        return true;
    }

    void activateBar() const {
        const std::array actions = { m_options.confirm, m_options.changeComponents, m_options.abort };
        call(actions.at(static_cast<size_t>(m_bar)));
    }

    bool mouseEvent(const ftxui::Mouse& mouse) {
        if (m_changeScroll.wheel(mouse) || m_decisionScroll.wheel(mouse) || m_barScroll.wheel(mouse))
            return true;
        const auto click = m_clicks.classify(mouse);
        if (click == Click::None)
            return false;
        if (const auto row = m_barScroll.rowAt(mouse))
            clickBar(*row, click);
        else if (const auto changed = m_changeScroll.rowAt(mouse))
            clickPane(Pane::Changes, *changed, click);
        else if (const auto decided = m_decisionScroll.rowAt(mouse))
            clickPane(Pane::Decisions, *decided, click);
        else
            return false;
        return true;
    }

    void clickBar(qsizetype row, Click click) {
        if (row >= barLabels().size())
            return;
        m_inBar = true;
        m_bar = row;
        if (click == Click::Double)
            activateBar();
    }

    void clickPane(Pane pane, qsizetype row, Click click) {
        const auto list = rows(pane);
        const auto hit = row < list.size() && list.at(row).selectable;
        if (click == Click::Double && !hit)
            return;
        const auto target = nearestRow(list, row);
        if (target < 0)
            return;
        m_pane = pane;
        m_inBar = false;
        cursor(pane) = target;
        if (click == Click::Double)
            call(list.at(target).toggle);
    }
};

} // namespace

ftxui::Component reviewView(ReviewModel& model, const Theme& theme, ReviewViewOptions options) {
    const auto view = std::make_shared<ReviewView>(model, theme, std::move(options));
    return ftxui::CatchEvent(ftxui::Renderer([view] {
        return view->render();
    }),
        [view](ftxui::Event event) {
            return view->onEvent(std::move(event));
        });
}

} // namespace caelestia::cli::tui
