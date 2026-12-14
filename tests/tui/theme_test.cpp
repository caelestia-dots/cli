#include <qobject.h>
#include <qtest.h>

#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/screen.hpp>

#include "tui/theme.hpp"

using caelestia::cli::tui::page;
using caelestia::cli::tui::pane;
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

    void otherTerminalsAreNot() {
        for (const auto* term : { u"xterm-256color", u"foot", u"" }) {
            const auto theme = themeFor(term);
            QVERIFY(!theme.ascii);
            QCOMPARE(theme.border, ftxui::ROUNDED);
        }
    }

    void asciiThemeUsesConsoleGlyphsOnly() {
        const auto theme = themeFor(u"linux");
        applyTheme(theme);

        ftxui::Elements lines;
        for (int i = 0; i < 40; i++)
            lines.push_back(ftxui::text("line " + std::to_string(i)));
        const auto doc = ftxui::vbox(std::move(lines)) | scrollable(theme) | ftxui::borderStyled(theme.border);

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
