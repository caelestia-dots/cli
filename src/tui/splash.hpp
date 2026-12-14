#pragma once

#include <ftxui/component/component.hpp>

#include <functional>

#include "tui/theme.hpp"

namespace caelestia::cli::tui {

struct SplashActions {
    std::function<void()> begin;
    std::function<void()> quit;
    std::function<void()> settled;
    std::function<void()> exiting;
};

[[nodiscard]] ftxui::Component splashView(const Theme& theme, SplashActions actions);

} // namespace caelestia::cli::tui
