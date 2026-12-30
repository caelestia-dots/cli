#include "context.hpp"

#include <qfile.h>
#include <qfuture.h>
#include <qjsondocument.h>
#include <qjsonobject.h>
#include <qtimer.h>

#include <caelestia/dots/generator.hpp>
#include <caelestia/dots/legacy.hpp>

#include <stdexcept>

#include "common/apps.hpp"
#include "common/future.hpp"
#include "common/output.hpp"

namespace caelestia::cli::dots {

using Qt::StringLiterals::operator""_s;
namespace lib = caelestia::dots;
namespace output = common::output;

namespace {

struct ConfigOverride {
    lib::Config config;
    bool hasSource;
};

ConfigOverride loadConfig(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        throw std::runtime_error(u"cannot read %1"_s.arg(path).toStdString());

    const auto json = file.readAll();
    return {
        .config = lib::parseConfig(json),
        .hasSource = QJsonDocument::fromJson(json).object().contains(u"source"),
    };
}

lib::Manifest manifestAt(const lib::Source& source, const QString& revision) {
    return lib::parseManifest(source.textAt(revision, lib::k_manifestFile.toString()));
}

std::optional<lib::legacy::Install> loadExisting(Context& context) {
    context.existingConfig = lib::loadConfig();
    context.state = lib::loadState();

    if (context.existingConfig) {
        context.sourceSpec = context.existingConfig->source;
    } else if (const auto legacyInstall = lib::legacy::detectState()) {
        context.sourceSpec = legacyInstall->source;
        return legacyInstall;
    }

    return std::nullopt;
}

void loadSourceSpec(Context& context, const Args& args, const std::optional<ConfigOverride>& configOverride) {
    if (!args.source || !args.branch) {
        if (configOverride && configOverride->hasSource)
            context.sourceSpec = configOverride->config.source;
        else if (context.existingConfig)
            context.sourceSpec = context.existingConfig->source;
    }

    if (args.source)
        context.sourceSpec.url = *args.source;
    if (args.branch)
        context.sourceSpec.branch = *args.branch;
}

void awaitSourceEnsure(lib::Source& source, bool interactive, const QString& message) {
    const auto future = QtFuture::makeReadyVoidFuture().then(QtFuture::Launch::Async, [&source] {
        try {
            source.ensure();
            return std::exception_ptr{};
        } catch (...) {
            return std::current_exception();
        }
    });
    if (const auto err = common::awaitWithMessage(future, interactive, message))
        std::rethrow_exception(err);
}

void migrateLegacy(Context& context, const lib::legacy::Install& legacyInstall, bool interactive) {
    lib::Source source(context.sourceSpec);
    awaitSourceEnsure(source, interactive, u"Migrating legacy state..."_s);
    const auto manifest = manifestAt(source, source.tip());

    context.existingConfig = lib::legacy::migrateConfig(legacyInstall, manifest);
    context.state = lib::legacy::migrateState(legacyInstall);
    context.migrated = true;
}

void loadSource(Context& context, const Traits& traits, bool interactive) {
    context.source = std::make_shared<lib::Source>(context.sourceSpec);
    if (traits.pullDots || !context.source->exists() || !context.source->hasRev(context.state.appliedRev))
        awaitSourceEnsure(*context.source, interactive, u"Fetching dots repo..."_s);

    context.revision = traits.pullDots ? context.source->tip() : context.state.appliedRev;
    if (!context.source->hasRev(context.revision))
        throw std::runtime_error("the installed version is missing from the dots source; run `caelestia update`");

    context.source->checkout(context.revision);
    context.manifest = manifestAt(*context.source, context.revision);
}

void pullDots(Context& context, const lib::Generator& generator, const lib::Config& existing) {
    context.subjects = context.source->subjectsBetween(context.state.appliedRev, context.revision);

    try {
        const auto installed = manifestAt(*context.source, context.state.appliedRev);
        const auto reconcile = generator.reconcile(installed, existing);
        context.initialConfig = generator.resolve(reconcile, existing);

        for (const auto& group : reconcile.newGroups) {
            auto defaults = group.defaults.values();
            defaults.sort();
            context.newMembers.insert(group.name, defaults);
        }

        for (auto it = reconcile.newMembers.cbegin(); it != reconcile.newMembers.cend(); ++it)
            context.newMembers[it.key()] += it.value();
    } catch (const lib::ManifestError&) {
        output::warn(u"The installed manifest is unreadable; keeping the existing components"_s);
    } catch (const lib::SourceError&) {
        output::warn(u"The installed manifest is missing; keeping the existing components"_s);
    }
}

void loadInitialConfig(Context& context, const Traits& traits, const std::optional<ConfigOverride>& configOverride) {
    const lib::Generator generator(context.manifest);
    const auto defaults = generator.defaults();
    context.initialConfig = context.existingConfig.value_or(defaults);

    if (!context.migrated && context.existingConfig && traits.pullDots &&
        context.source->hasRev(context.state.appliedRev))
        pullDots(context, generator, *context.existingConfig);

    context.initialConfig.source = context.sourceSpec;

    if (configOverride) {
        context.initialConfig.version = configOverride->config.version;
        context.initialConfig.groups = configOverride->config.groups;

        if (const auto validation = lib::validate(context.manifest, context.initialConfig); !validation.ok())
            throw std::runtime_error(validation.errors.join(u'\n').toStdString());
        if (context.existingConfig && context.initialConfig.source != context.existingConfig->source)
            throw std::runtime_error("edit cannot change the source; use `caelestia update --source`");
    }
}

} // namespace

bool Context::unchanged(const lib::Config& config) const {
    return revision == state.appliedRev && existingConfig == config;
}

Context getContext(const Traits& traits, const Args& args, packages::Mode mode, bool interactive) {
    Context context;

    // Load passed-in config first so we can throw on invalid
    std::optional<ConfigOverride> config;
    if (args.config)
        config = loadConfig(*args.config);

    if (const auto backends = packages::backends(mode, QCoreApplication::instance()); !backends.isEmpty())
        context.backend = backends.first();

    std::optional<lib::legacy::Install> legacyInstall;
    if (traits.readExisting)
        legacyInstall = loadExisting(context);

    loadSourceSpec(context, args, config);

    if (legacyInstall)
        migrateLegacy(context, *legacyInstall, interactive);

    if (traits.readExisting && (!context.existingConfig || context.state.appliedRev.isEmpty()))
        throw std::runtime_error("dots not installed yet. Run `caelestia install` first.");

    std::optional<QFuture<packages::UpdateCheck>> systemUpdates;
    if (traits.upgrade && !args.noUpgrade && context.backend)
        systemUpdates = context.backend->updates(true);

    std::optional<QFuture<flatpak::UpdateCheck>> flatpakUpdates;
    if (traits.upgrade && !args.noUpgrade && !args.noFlatpak && flatpak::available())
        flatpakUpdates = QtFuture::makeReadyVoidFuture().then(QtFuture::Launch::Async, [] {
            return flatpak::check();
        });

    // Network bound, so run both the system update check and this in parallel
    loadSource(context, traits, interactive);

    if (systemUpdates)
        context.systemCheck =
            common::awaitWithMessage(*systemUpdates, interactive, u"Checking for system updates..."_s);
    if (flatpakUpdates)
        context.flatpakCheck =
            common::awaitWithMessage(*flatpakUpdates, interactive, u"Checking for Flatpak updates..."_s);

    loadInitialConfig(context, traits, config);

    if (traits.readExisting)
        for (const auto& group : std::as_const(context.manifest.groups)) {
            if (!group.app.isEmpty())
                context.currentApps.insert(group.app, common::appArgv(group.app));
        }

    return context;
}

} // namespace caelestia::cli::dots
