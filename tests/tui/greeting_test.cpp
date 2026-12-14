#include <qtest.h>

#include <ftxui/component/component.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/component/mouse.hpp>
#include <ftxui/screen/screen.hpp>

#include <string>

#include "tui/greeting.hpp"
#include "tui/theme.hpp"

using caelestia::cli::tui::greetingView;
using caelestia::cli::tui::themeFor;
using ftxui::Event;
using Qt::StringLiterals::operator""_s;

namespace {

class GreetingTest : public QObject {
    Q_OBJECT

private:
    int m_begins = 0;
    int m_quits = 0;
    ftxui::Component m_view;

    [[nodiscard]] std::string draw() const {
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(60), ftxui::Dimension::Fixed(12));
        ftxui::Render(screen, m_view->Render());
        return screen.ToString();
    }

private slots:

    void init() {
        m_begins = 0;
        m_quits = 0;
        m_view = greetingView(themeFor(u"linux"), { u"Welcome!"_s, QString(), u"  - Install config files"_s },
            {
                .begin =
                    [this] {
                        m_begins++;
                    },
                .quit =
                    [this] {
                        m_quits++;
                    },
            });
    }

    void showsLinesAndPrompt() {
        const auto screen = draw();
        QVERIFY(screen.find("Welcome!") != std::string::npos);
        QVERIFY(screen.find("  - Install config files") != std::string::npos);
        QVERIFY(screen.find("Press any key to continue") != std::string::npos);
    }

    void keyBegins() {
        QVERIFY(m_view->OnEvent(Event::Return));
        QCOMPARE(m_begins, 1);
        QCOMPARE(m_quits, 0);
    }

    void clickBegins() {
        const ftxui::Mouse mouse{ .button = ftxui::Mouse::Left, .motion = ftxui::Mouse::Pressed, .x = 5, .y = 5 };
        QVERIFY(m_view->OnEvent(Event::Mouse("", mouse)));
        QCOMPARE(m_begins, 1);
    }

    void escapeQuits() {
        QVERIFY(m_view->OnEvent(Event::Escape));
        QCOMPARE(m_quits, 1);
        QCOMPARE(m_begins, 0);
    }

    void ctrlCPassesThrough() {
        QVERIFY(!m_view->OnEvent(Event::CtrlC));
        QCOMPARE(m_begins, 0);
        QCOMPARE(m_quits, 0);
    }
};

} // namespace

QTEST_APPLESS_MAIN(GreetingTest)

#include "greeting_test.moc"
