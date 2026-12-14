#include <qtest.h>

#include <ftxui/component/animation.hpp>
#include <ftxui/component/component.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/component/mouse.hpp>
#include <ftxui/screen/screen.hpp>

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>
#include <vector>

#include "tui/splash.hpp"
#include "tui/splashtimeline.hpp"
#include "tui/theme.hpp"

using caelestia::cli::tui::k_exitDuration;
using caelestia::cli::tui::SplashActions;
using caelestia::cli::tui::splashView;
using caelestia::cli::tui::themeFor;
using ftxui::Event;

namespace {

constexpr auto k_lastRow = R"(\____/\__,_/\___/_/\___/____/\__/_/\__,_/)";
constexpr auto k_prompt = "Press any key to begin";

class SplashTest : public QObject {
    Q_OBJECT

private:
    int m_begins = 0;
    int m_quits = 0;
    ftxui::Component m_view;

    void make() {
        m_begins = 0;
        m_quits = 0;
        SplashActions actions{
            .begin =
                [this] {
                    m_begins++;
                },
            .quit =
                [this] {
                    m_quits++;
                },
        };
        m_view = splashView(themeFor(u"linux"), std::move(actions));
    }

    void advance(int ms) {
        ftxui::animation::Params params{ std::chrono::milliseconds(ms) };
        m_view->OnAnimation(params);
    }

    void finishExit() {
        advance(0);
        advance(static_cast<int>(k_exitDuration.count()));
    }

    [[nodiscard]] std::string draw(int cols, int rows) const {
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(cols), ftxui::Dimension::Fixed(rows));
        ftxui::Render(screen, m_view->Render());
        return screen.ToString();
    }

    [[nodiscard]] std::vector<std::string> drawRows(int cols, int rows) const {
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(cols), ftxui::Dimension::Fixed(rows));
        ftxui::Render(screen, m_view->Render());
        std::vector<std::string> lines;
        for (int y = 0; y < rows; y++) {
            std::string line;
            for (int x = 0; x < cols; x++) {
                const auto& glyph = screen.PixelAt(x, y).character;
                line += glyph.empty() ? " " : glyph;
            }
            lines.push_back(line);
        }
        return lines;
    }

    [[nodiscard]] static bool has(const std::string& screen, const std::string& text) {
        return screen.find(text) != std::string::npos;
    }

    [[nodiscard]] static ftxui::Mouse mouse(ftxui::Mouse::Button button, ftxui::Mouse::Motion motion) {
        return { .button = button, .motion = motion, .x = 5, .y = 5 };
    }

private slots:

    void init() { make(); }

    void startsEmpty() {
        const auto screen = draw(80, 24);
        QVERIFY(!has(screen, k_prompt));
        QVERIFY(!has(screen, k_lastRow));
        QVERIFY(!has(screen, "|"));
    }

    void settles() {
        advance(3000);
        const auto screen = draw(80, 24);
        QVERIFY(has(screen, "Press any key to begin"));
        QVERIFY(has(screen, k_lastRow));
        QVERIFY(!has(screen, "|"));
    }

    void gapAboveWordmark() {
        advance(3000);
        const auto lines = drawRows(80, 24);
        const auto first = std::ranges::find_if(lines, [](const std::string& line) {
            return has(line, "______");
        });
        QVERIFY(first != lines.end());
        QVERIFY(first - lines.begin() >= 2);
        QCOMPARE(*(first - 1), std::string(80, ' '));
        QVERIFY(*(first - 2) != std::string(80, ' '));
    }

    void typesLetters() {
        advance(2160);
        const auto screen = draw(80, 24);
        QVERIFY(has(screen, "/ /___"));
        QVERIFY(has(screen, R"(\____/)"));
        QVERIFY(!has(screen, k_lastRow));
        QVERIFY(!has(screen, "|"));
        const auto lines = drawRows(80, 24);
        const auto bottom = std::ranges::find_if(lines, [](const std::string& line) {
            return has(line, R"(\____/)");
        });
        QVERIFY(bottom != lines.end());
        QVERIFY(bottom->substr(0, bottom->find_last_not_of(' ') + 1).ends_with(R"(\____/)"));
    }

    void settledFiresOnce() {
        int settled = 0;
        SplashActions actions{
            .begin =
                [] {
                },
            .quit =
                [] {
                },
            .settled =
                [&settled] {
                    settled++;
                },
        };
        m_view = splashView(themeFor(u"linux"), std::move(actions));
        advance(2699);
        QCOMPARE(settled, 0);
        advance(1);
        QCOMPARE(settled, 1);
        advance(5000);
        QCOMPARE(settled, 1);
    }

    void shortTerminal() {
        for (const auto [cols, rows] : { std::pair{ 60, 12 }, std::pair{ 80, 19 } }) {
            make();
            advance(3000);
            const auto screen = draw(cols, rows);
            QVERIFY(has(screen, k_prompt));
            QVERIFY(!has(screen, k_lastRow));
            QVERIFY(screen.find_first_of("@%#*") != std::string::npos);
        }
    }

    void keyBeginsAfterExitTimedFromNextFrame() {
        QVERIFY(m_view->OnEvent(Event::Character('x')));
        QCOMPARE(m_begins, 0);
        advance(100);
        advance(static_cast<int>(k_exitDuration.count()) - 1);
        QCOMPARE(m_begins, 0);
        advance(1);
        QCOMPARE(m_begins, 1);
        advance(1000);
        QCOMPARE(m_begins, 1);
        QCOMPARE(m_quits, 0);
    }

    void secondKeySkipsExit() {
        QVERIFY(m_view->OnEvent(Event::Character('x')));
        QVERIFY(m_view->OnEvent(Event::Character('x')));
        QCOMPARE(m_begins, 1);
        QVERIFY(m_view->OnEvent(Event::Character('x')));
        finishExit();
        QCOMPARE(m_begins, 1);
    }

    void exitCollapses() {
        advance(3000);
        QVERIFY(m_view->OnEvent(Event::Return));
        advance(100);
        QVERIFY(!has(draw(80, 24), k_prompt));
        QVERIFY(has(draw(80, 24), k_lastRow));
        advance(100);
        QVERIFY(!has(draw(80, 24), k_lastRow));
        QVERIFY(draw(80, 24).find_first_of("@%#*") != std::string::npos);
        advance(90);
        QVERIFY(!has(draw(80, 24), R"(\____/)"));
        advance(110);
        QCOMPARE(draw(80, 24).find_first_not_of(" \r\n"), std::string::npos);
    }

    void quitDuringExit() {
        QVERIFY(m_view->OnEvent(Event::Return));
        QVERIFY(m_view->OnEvent(Event::Escape));
        QCOMPARE(m_quits, 1);
        QCOMPARE(m_begins, 0);
    }

    void exitingFiresOnceAndStopsSettling() {
        int settled = 0;
        int exiting = 0;
        SplashActions actions{
            .begin =
                [] {
                },
            .quit =
                [] {
                },
            .settled =
                [&settled] {
                    settled++;
                },
            .exiting =
                [&exiting] {
                    exiting++;
                },
        };
        m_view = splashView(themeFor(u"linux"), std::move(actions));
        advance(2500);
        QVERIFY(m_view->OnEvent(Event::Return));
        QVERIFY(m_view->OnEvent(Event::Return));
        advance(1000);
        QCOMPARE(exiting, 1);
        QCOMPARE(settled, 0);
    }

    void specialKeyBegins() {
        QVERIFY(m_view->OnEvent(Event::ArrowDown));
        finishExit();
        QCOMPARE(m_begins, 1);
        QCOMPARE(m_quits, 0);
    }

    void ctrlCPassesThrough() {
        QVERIFY(!m_view->OnEvent(Event::CtrlC));
        QCOMPARE(m_begins, 0);
        QCOMPARE(m_quits, 0);
    }

    void nonKeyEventsIgnored() {
        QVERIFY(m_view->OnEvent(Event::Custom));
        QVERIFY(m_view->OnEvent(Event::CursorPosition("", 1, 1)));
        QVERIFY(m_view->OnEvent(Event::CursorShape("", 2)));
        QVERIFY(m_view->OnEvent(Event::TerminalNameVersion("", "foot", 1)));
        QVERIFY(m_view->OnEvent(Event::TerminalEmulator("", "foot", "1")));
        QVERIFY(m_view->OnEvent(Event::TerminalCapabilities("", { 1 })));
        QCOMPARE(m_begins, 0);
        QCOMPARE(m_quits, 0);
    }

    void returnBegins() {
        QVERIFY(m_view->OnEvent(Event::Return));
        finishExit();
        QCOMPARE(m_begins, 1);
    }

    void clickBegins() {
        QVERIFY(m_view->OnEvent(Event::Mouse("", mouse(ftxui::Mouse::Left, ftxui::Mouse::Pressed))));
        finishExit();
        QCOMPARE(m_begins, 1);
    }

    void motionIgnored() {
        QVERIFY(m_view->OnEvent(Event::Mouse("", mouse(ftxui::Mouse::None, ftxui::Mouse::Moved))));
        QVERIFY(m_view->OnEvent(Event::Mouse("", mouse(ftxui::Mouse::WheelDown, ftxui::Mouse::Pressed))));
        QCOMPARE(m_begins, 0);
        QCOMPARE(m_quits, 0);
    }

    void escapeQuits() {
        QVERIFY(m_view->OnEvent(Event::Escape));
        QCOMPARE(m_quits, 1);
        QCOMPARE(m_begins, 0);
    }

    void qQuits() {
        QVERIFY(m_view->OnEvent(Event::Character('q')));
        QCOMPARE(m_quits, 1);
        QCOMPARE(m_begins, 0);
    }
};

} // namespace

QTEST_APPLESS_MAIN(SplashTest)

#include "splash_test.moc"
