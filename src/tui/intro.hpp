#pragma once

#include <qtypes.h>

#include <ftxui/component/event.hpp>

namespace caelestia::cli::tui {

enum class IntroInput : quint8 {
    Ignore,
    Begin,
    Quit,
    Pass,
};

// how a "press any key" screen treats an event
[[nodiscard]] IntroInput classifyIntroInput(ftxui::Event event);

} // namespace caelestia::cli::tui
