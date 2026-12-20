#pragma once

#include <qhash.h>
#include <qstring.h>
#include <qstringlist.h>
#include <qtypes.h>

#include <caelestia/dots/config.hpp>
#include <caelestia/dots/manifest.hpp>
#include <caelestia/dots/plan.hpp>

#include <functional>
#include <optional>

#include "tui/reviewmodel.hpp"

namespace caelestia::cli::tui {

struct FlowOptions {
    QString title;
    QString confirmLabel;
    const dots::Manifest* manifest = nullptr;
    dots::Config config;
    QHash<QString, QStringList> newMembers;
    QHash<QString, QStringList> currentApps; // Configured argv per app

    enum class Start : quint8 {
        Configure,
        Review,
    } start;

    bool splash = false;
    // shown after the splash when not empty; the first line is the heading
    QStringList greeting;

    // Plans for a config and the default apps the user chose; called each
    // time the review is entered
    std::function<ReviewInput(const dots::Config&, const QHash<QString, QStringList>&)> review;
};

struct FlowResult {
    dots::Config config;
    dots::Plan plan;
    ReviewChoices choices;
    QHash<QString, QStringList> apps; // Default apps to write
};

// runs full screen until confirmed or aborted (nullopt)
[[nodiscard]] std::optional<FlowResult> runFlow(const FlowOptions& options);

} // namespace caelestia::cli::tui
