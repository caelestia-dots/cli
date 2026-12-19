#pragma once

#include <qstring.h>

#include <ftxui/component/component.hpp>

#include <functional>

#include "tui/configuremodel.hpp"
#include "tui/theme.hpp"

namespace caelestia::cli::tui {

struct ConfigureViewOptions {
    QString title;
    std::function<void()> review;
    std::function<void()> abort;
};

[[nodiscard]] ftxui::Component configureView(ConfigureModel& model, const Theme& theme, ConfigureViewOptions options);

} // namespace caelestia::cli::tui
