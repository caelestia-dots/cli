#include "tui/intro.hpp"

#include <ftxui/component/mouse.hpp>

namespace caelestia::cli::tui {

namespace {

[[nodiscard]] bool isKeyPress(const ftxui::Event& event) {
    return event != ftxui::Event::Custom && !event.is_cursor_position() && !event.is_cursor_shape() &&
           !event.IsTerminalNameVersion() && !event.IsTerminalEmulator() && !event.IsTerminalCapabilities();
}

} // namespace

IntroInput classifyIntroInput(ftxui::Event event) {
    if (event.is_mouse()) {
        const auto& mouse = event.mouse();
        const auto pressed = mouse.motion == ftxui::Mouse::Pressed &&
                             (mouse.button == ftxui::Mouse::Left || mouse.button == ftxui::Mouse::Middle ||
                                 mouse.button == ftxui::Mouse::Right);
        return pressed ? IntroInput::Begin : IntroInput::Ignore;
    }
    if (event == ftxui::Event::CtrlC)
        return IntroInput::Pass;
    if (!isKeyPress(event))
        return IntroInput::Ignore;
    if (event == ftxui::Event::Escape || event == ftxui::Event::Character('q'))
        return IntroInput::Quit;
    return IntroInput::Begin;
}

} // namespace caelestia::cli::tui
