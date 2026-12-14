#include <qobject.h>
#include <qtest.h>

#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/screen.hpp>

#include "tui/theme.hpp"

using caelestia::cli::tui::cursorRow;
using caelestia::cli::tui::nearestSelectable;
using caelestia::cli::tui::page;
using caelestia::cli::tui::pane;
using caelestia::cli::tui::ScrollState;
using caelestia::cli::tui::Step;
using Qt::StringLiterals::operator""_s;
using caelestia::cli::tui::applyTheme;
using caelestia::cli::tui::scrollable;
using caelestia::cli::tui::themeFor;

namespace {

class ThemeTest : public QObject {
    Q_OBJECT

private slots:

    void linuxConsoleIsAscii() {
        const auto theme = themeFor(u"linux");
        QVERIFY(theme.ascii);
        QCOMPARE(theme.border, ftxui::LIGHT);
    }

    // the console draws bright colours with its bold state, which then leaks
    void linuxConsoleAvoidsBrightColours() {
        const auto theme = themeFor(u"linux");
        const auto doc = page(theme, u"Title"_s, Step::Configure,
            ftxui::hbox({ pane(theme, 0, "a", true, ftxui::text("a")), pane(theme, 1, "b", false, ftxui::text("b")) }),
            ftxui::text(""));
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(60), ftxui::Dimension::Fixed(5));
        ftxui::Render(screen, doc);
        const auto out = QString::fromStdString(screen.ToString());
        QVERIFY(out.contains(u"Title"_s));
        QVERIFY(!out.contains(u"\x1b[9"_s));
    }

    void activePaneTitleIsBoldGreen() {
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(30), ftxui::Dimension::Fixed(3));
        ftxui::Render(screen, pane(themeFor(u"foot"), 1, "Title", true, ftxui::text("x")));
        const auto& title = screen.PixelAt(6, 0);
        QCOMPARE(title.character, "T");
        QVERIFY(title.bold);
        QCOMPARE(title.foreground_color, ftxui::Color(ftxui::Color::Green));
    }

    void cursorTakesGivenColour() {
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(10), ftxui::Dimension::Fixed(1));
        ftxui::Render(screen, cursorRow(themeFor(u"linux"), true, ftxui::text("Abort"), ftxui::Color::Red));
        QCOMPARE(screen.PixelAt(0, 0).character, ">");
        QCOMPARE(screen.PixelAt(0, 0).foreground_color, ftxui::Color(ftxui::Color::Red));
    }

    void otherTerminalsAreNot() {
        for (const auto* term : { u"xterm-256color", u"foot", u"" }) {
            const auto theme = themeFor(term);
            QVERIFY(!theme.ascii);
            QCOMPARE(theme.border, ftxui::ROUNDED);
        }
    }

    void nearestSelectablePrefersBelowOnTie() {
        const auto odd = [](qsizetype i) {
            return i % 2 == 1;
        };
        QCOMPARE(nearestSelectable(3, 6, odd), 3);
        QCOMPARE(nearestSelectable(2, 6, odd), 3);
        QCOMPARE(nearestSelectable(0, 6, odd), 1);
        QCOMPARE(nearestSelectable(9, 6, odd), 5);
        QCOMPARE(nearestSelectable(-1, 6, odd), 1);
        QCOMPARE(nearestSelectable(2, 6,
                     [](qsizetype) {
                         return false;
                     }),
            -1);
    }

    void asciiThemeUsesConsoleGlyphsOnly() {
        const auto theme = themeFor(u"linux");
        applyTheme(theme);

        ftxui::Elements lines;
        for (int i = 0; i < 40; i++)
            lines.push_back(ftxui::text("line " + std::to_string(i)));
        ScrollState state;
        const auto doc = ftxui::vbox(std::move(lines)) | scrollable(theme, state) | ftxui::borderStyled(theme.border);

        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(80), ftxui::Dimension::Fixed(25));
        ftxui::Render(screen, doc);

        constexpr std::u32string_view k_allowed = U"─│┌┐└┘├┤";
        for (int y = 0; y < screen.dimy(); y++) {
            for (int x = 0; x < screen.dimx(); x++) {
                const auto glyph = QString::fromStdString(screen.PixelAt(x, y).character).toUcs4();
                for (const auto cp : glyph)
                    QVERIFY2(cp < 0x80 || k_allowed.find(static_cast<char32_t>(cp)) != std::u32string_view::npos,
                        qPrintable(QString::number(cp, 16)));
            }
        }
    }
};

} // namespace

QTEST_APPLESS_MAIN(ThemeTest)

#include "theme_test.moc"
