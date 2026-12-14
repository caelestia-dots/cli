#pragma once

#include <qstringlist.h>

#include <ftxui/component/component.hpp>

#include <functional>

#include "tui/theme.hpp"

namespace caelestia::cli::tui {

struct GreetingActions {
    std::function<void()> begin;
    std::function<void()> quit;
};

[[nodiscard]] QStringList installGreeting();

// the first line is the heading
[[nodiscard]] ftxui::Component greetingView(const Theme& theme, QStringList lines, GreetingActions actions);

} // namespace caelestia::cli::tui
