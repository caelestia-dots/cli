#pragma once

#include <qbytearray.h>
#include <qhash.h>
#include <qstring.h>
#include <qstringlist.h>

#include <caelestia/dots/applier.hpp>
#include <caelestia/dots/config.hpp>
#include <caelestia/dots/manifest.hpp>
#include <caelestia/dots/source.hpp>
#include <caelestia/dots/state.hpp>
#include <caelestia/packages/packages.hpp>

#include <memory>
#include <optional>

#include "tui/flow.hpp"
#include "dots.hpp"
#include "flatpak.hpp"

namespace caelestia::cli::dots {

struct Traits {
    bool readExisting;
    bool pullDots;
    bool upgrade;
    bool backup;
    caelestia::dots::Applier::Phase phase;
    tui::FlowOptions::Start start;
    bool splash;
    QStringList greeting;
    QString title;
    QString confirmLabel;
    QStringList done;
};

struct Request {
    const Traits& traits;
    const Args& args;
    bool interactive;
    packages::Mode mode;
    std::optional<QByteArray> configJson;
};

struct Context {
    packages::Backend* backend = nullptr;
    std::optional<caelestia::dots::Config> existingConfig;
    caelestia::dots::State state;
    bool migrated = false;
    caelestia::dots::SourceSpec sourceSpec;
    std::shared_ptr<caelestia::dots::Source> source;
    QString revision;
    caelestia::dots::Manifest manifest;
    packages::UpdateCheck systemCheck;
    flatpak::UpdateCheck flatpakCheck;
    caelestia::dots::Config initialConfig;
    QStringList subjects;
    QHash<QString, QStringList> newMembers;
    QHash<QString, QStringList> currentApps;

    [[nodiscard]] bool unchanged(const caelestia::dots::Config& config) const;
};

void requireValid(const caelestia::dots::Validation& validation);

[[nodiscard]] Context getContext(const Traits& traits, const Args& args, packages::Mode mode, bool interactive);

} // namespace caelestia::cli::dots
