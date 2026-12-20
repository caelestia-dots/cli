#pragma once

#include <qstring.h>

#include <ftxui/component/component.hpp>

#include <functional>

#include "tui/reviewmodel.hpp"
#include "tui/theme.hpp"

namespace caelestia::cli::tui {

struct ReviewViewOptions {
    QString title;
    QString confirmLabel;
    std::function<void()> confirm;
    std::function<void()> changeComponents;
    std::function<void()> abort;
};

[[nodiscard]] ftxui::Component reviewView(ReviewModel& model, const Theme& theme, ReviewViewOptions options);

} // namespace caelestia::cli::tui
