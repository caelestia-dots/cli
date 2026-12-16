#pragma once

#include <qhash.h>
#include <qstring.h>
#include <qstringlist.h>

#include <caelestia/dots/applier.hpp>
#include <caelestia/dots/config.hpp>
#include <caelestia/dots/legacy.hpp>
#include <caelestia/dots/manifest.hpp>
#include <caelestia/dots/plan.hpp>
#include <caelestia/dots/source.hpp>
#include <caelestia/dots/state.hpp>
#include <caelestia/packages/packages.hpp>

#include <memory>

namespace caelestia::cli::common {

[[nodiscard]] dots::Manifest manifestAt(const dots::Source& source, const QString& revision);

struct LegacyMigration {
    dots::Config config;
    dots::State state;
};

[[nodiscard]] LegacyMigration migrateLegacy(const dots::legacy::Install& install);

[[nodiscard]] packages::Backend* firstBackend(packages::Mode mode);

[[nodiscard]] QStringList appKeys(const dots::Manifest& manifest);

// Manifest::appDefaults plus the explicit choices, without entries that are already set
[[nodiscard]] QHash<QString, QStringList> appChanges(const dots::Manifest& manifest, const dots::Config& config,
    const QHash<QString, QStringList>& current, const QHash<QString, QStringList>& chosen = {});

void waitFor(const std::unique_ptr<packages::Transaction>& transaction);

void overwriteConflicts(dots::Plan& plan, const QStringList& overwrite);

void runApplier(dots::Plan plan, const std::shared_ptr<dots::Source>& source, const dots::State& state,
    packages::Backend* backend, packages::Mode mode, dots::Applier::Phase phase);

} // namespace caelestia::cli::common
