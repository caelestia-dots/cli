#include "tui/greeting.hpp"

#include <ftxui/component/component_base.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>

#include <memory>
#include <utility>

#include "tui/intro.hpp"

namespace caelestia::cli::tui {

using Qt::StringLiterals::operator""_s;

namespace {

class GreetingView : public ftxui::ComponentBase {
public:
    GreetingView(Theme theme, QStringList lines, GreetingActions actions)
        : m_theme(std::move(theme))
        , m_lines(std::move(lines))
        , m_actions(std::move(actions)) {}

    ftxui::Element OnRender() override {
        ftxui::Elements body;
        const auto rest = m_lines.sliced(1);
        for (const auto& line : rest)
            body.push_back(ftxui::text(line.toStdString()));
        return ftxui::vbox({
                   ftxui::text(m_lines.constFirst().toStdString()) | ftxui::bold | ftxui::color(m_theme.accent) |
                       ftxui::hcenter,
                   ftxui::vbox(std::move(body)) | ftxui::hcenter,
                   ftxui::text(""),
                   ftxui::text("Press any key to continue") | ftxui::dim | ftxui::hcenter,
               }) |
               ftxui::center;
    }

    bool OnEvent(ftxui::Event event) override {
        switch (classifyIntroInput(event)) {
        case IntroInput::Pass:
            return false;
        case IntroInput::Begin:
            m_actions.begin();
            break;
        case IntroInput::Quit:
            m_actions.quit();
            break;
        case IntroInput::Ignore:
            break;
        }
        return true;
    }

private:
    Theme m_theme;
    QStringList m_lines;
    GreetingActions m_actions;
};

} // namespace

QStringList installGreeting() {
    return {
        u"Welcome to Caelestia!"_s,
        QString(),
        u"This installer will:"_s,
        u"  - Install dependencies"_s,
        u"  - Install config files"_s,
        QString(),
        u"It will not:"_s,
        u"  - Set up hardware/system level configs (e.g. drivers)"_s,
        u"  - Mine crypto"_s,
        u"  - Turn you into an Ado fan (unfortunately)"_s,
    };
}

ftxui::Component greetingView(const Theme& theme, QStringList lines, GreetingActions actions) {
    return std::make_shared<GreetingView>(theme, std::move(lines), std::move(actions));
}

} // namespace caelestia::cli::tui
