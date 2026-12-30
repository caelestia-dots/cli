#include <qdir.h>
#include <qfile.h>
#include <qfileinfo.h>
#include <qfuture.h>
#include <qjsonarray.h>
#include <qlist.h>
#include <qtextstream.h>

#include <caelestia/config/config.hpp>
#include <caelestia/dots/applier.hpp>
#include <caelestia/dots/backup.hpp>
#include <caelestia/dots/config.hpp>
#include <caelestia/dots/generator.hpp>
#include <caelestia/dots/legacy.hpp>
#include <caelestia/dots/plan.hpp>
#include <caelestia/dots/source.hpp>
#include <caelestia/dots/state.hpp>
#include <caelestia/packages/packages.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

#include "common/error.hpp"
#include "common/output.hpp"
#include "tui/flow.hpp"
#include "tui/greeting.hpp"
#include "tui/reviewmodel.hpp"
#include "tui/theme.hpp"
#include "context.hpp"
#include "dots.hpp"

namespace caelestia::cli::dots {

using Qt::StringLiterals::operator""_s;
namespace lib = caelestia::dots;
namespace output = common::output;

namespace {

constexpr QStringView k_backupArchive = u"caelestia-backup.tar.zst";

struct Review {
    tui::ReviewInput input;
    lib::Validation validation;
};

const Traits& traitsFor(Command command) {
    static const std::array<Traits, 3> k_traits{
        Traits{
            .readExisting = false,
            .pullDots = true,
            .upgrade = true,
            .backup = true,
            .phase = lib::Applier::Phase::Install,
            .start = tui::FlowOptions::Start::Configure,
            .splash = true,
            .greeting = tui::installGreeting(),
            .title = u"Install Caelestia"_s,
            .confirmLabel = u"Install"_s,
            .done = {
                u"All done! Caelestia has been installed."_s,
                u"A few things to finish up:"_s,
                u"  - A reboot is recommended for all changes to take effect"_s,
                u"  - Edit `~/.config/caelestia/config.json` to configure your default apps"_s,
                u"  - Edit `~/.config/caelestia/hypr-vars.lua` to change keybinds to your liking"_s,
                u"  - Edit `~/.config/caelestia/hypr-user.lua` to set your monitor layout and other Hyprland configs"_s,
                u"  - Run `caelestia update` later to pull in the latest changes"_s,
                u"Enjoy! For support (or to just hang out), join our Discord server: "
                "https://caelestiashell.com/discord"_s,
            },
        },
        Traits{
            .readExisting = true,
            .pullDots = true,
            .upgrade = true,
            .backup = false,
            .phase = lib::Applier::Phase::Update,
            .start = tui::FlowOptions::Start::Review,
            .splash = false,
            .greeting = {},
            .title = u"Update Caelestia"_s,
            .confirmLabel = u"Update"_s,
            .done = { u"Update complete."_s },
        },
        Traits{
            .readExisting = true,
            .pullDots = false,
            .upgrade = false,
            .backup = false,
            .phase = lib::Applier::Phase::Edit,
            .start = tui::FlowOptions::Start::Configure,
            .splash = false,
            .greeting = {},
            .title = u"Edit Caelestia configuration"_s,
            .confirmLabel = u"Apply"_s,
            .done = { u"Edit complete."_s },
        },
    };
    return k_traits[static_cast<std::size_t>(command)];
}

QString backupArchive() {
    return QDir::current().filePath(k_backupArchive.toString());
}

void waitForTransaction(const std::unique_ptr<packages::Transaction>& transaction) {
    QEventLoop loop;
    QObject::connect(transaction.get(), &packages::Transaction::outputLine, &loop, &output::info);
    QObject::connect(transaction.get(), &packages::Transaction::finished, &loop, &QEventLoop::quit);
    if (transaction->running())
        loop.exec();
    if (!transaction->succeeded())
        throw std::runtime_error(transaction->output().join(u'\n').toStdString());
}

QStringList filesToBackup(const lib::Plan& plan, const QHash<QString, QStringList>& apps) {
    QStringList files;
    for (const auto& change : plan.place)
        files << change.dest;
    if (!apps.isEmpty())
        files << config::Config::configPath();
    return files;
}

QStringList installedPackages(const packages::Backend* backend, const QStringList& keys) {
    QStringList out;
    if (!backend)
        return out;
    QList<std::pair<QString, QFuture<QList<packages::Package>>>> pending;
    for (const auto& key : keys) {
        if (!key.startsWith(packages::k_localPrefix))
            pending.append({ key, backend->lookup(key) });
    }
    for (auto& [key, lookup] : pending) {
        if (std::ranges::any_of(lookup.result(), [&key](const packages::Package& package) {
                return package.name == key;
            }))
            out << key;
    }
    return out;
}

Review review(const Traits& traits, const Args& args, const Context& context, const lib::Config& config,
    const QHash<QString, QStringList>& chosenApps = {}) {
    auto validation = lib::validate(context.manifest, config);
    auto plan = lib::plan(context.manifest, config, context.state, *context.source, context.revision, context.backend);

    // Overwrite everything if readExisting is off
    if (!traits.readExisting) {
        plan.place.append(plan.conflicts);
        plan.conflicts.clear();
    }

    auto warnings = validation.errors + validation.warnings + plan.warnings + context.systemCheck.warnings +
                    context.flatpakCheck.warnings;

    auto appChanges = context.manifest.appDefaults(config, context.currentApps);
    for (auto it = chosenApps.cbegin(); it != chosenApps.cend(); ++it)
        appChanges.insert(it.key(), it.value());
    appChanges.removeIf([&current = context.currentApps](const auto& entry) {
        return current.value(entry.key()) == entry.value();
    });

    auto backupFiles = traits.backup && !args.noBackup ? filesToBackup(plan, appChanges) : QStringList{};

    auto installed = installedPackages(context.backend, plan.packagesToInstall);

    QList<tui::FlatpakUpdate> flatpakUpdates;
    for (const auto& update : context.flatpakCheck.updates) {
        flatpakUpdates << tui::FlatpakUpdate{
            .application = update.application,
            .version = update.version,
            .newVersion = update.newVersion,
            .installation = update.installation,
        };
    }

    return {
        .input = {
            .plan = std::move(plan),
            .installedPackages = std::move(installed),
            .systemUpdates = context.systemCheck.updates,
            .flatpakUpdates = std::move(flatpakUpdates),
            .subjects = context.subjects,
            .warnings = std::move(warnings),
            .appChanges = std::move(appChanges),
            .currentApps = context.currentApps,
            .backupFiles = std::move(backupFiles),
            .backupExists = QFileInfo::exists(backupArchive()),
        },
        .validation = std::move(validation),
    };
}

std::optional<tui::FlowResult> decideByDefaults(const Context& context, const Review& reviewed) {
    if (!reviewed.validation.ok())
        throw std::runtime_error(reviewed.validation.errors.join(u'\n').toStdString());

    const tui::ReviewModel model(reviewed.input);
    QTextStream out(stdout);
    out << model.text().join(u'\n') << u'\n';
    if (model.warnsBackupOverwrite())
        throw std::runtime_error(
            u"a backup already exists at %1; remove it or pass --no-backup"_s.arg(backupArchive()).toStdString());

    return tui::FlowResult{
        .config = context.initialConfig,
        .plan = reviewed.input.plan,
        .choices = model.choices(),
        .apps = reviewed.input.appChanges,
    };
}

std::optional<tui::FlowResult> decideInteractive(const Traits& traits, const Args& args, const Context& context) {
    auto start = traits.start;
    if (args.config) // Skip configure if a config is passed in
        start = tui::FlowOptions::Start::Review;
    else if (context.existingConfig && context.sourceSpec != context.existingConfig->source)
        start = tui::FlowOptions::Start::Configure; // Configure if the source changed

    return tui::runFlow({
        .title = traits.title,
        .confirmLabel = traits.confirmLabel,
        .manifest = &context.manifest,
        .config = context.initialConfig,
        .newMembers = context.newMembers,
        .currentApps = context.currentApps,
        .start = start,
        .splash = traits.splash,
        .greeting = traits.greeting,
        .review =
            [&](const lib::Config& picked, const QHash<QString, QStringList>& chosenApps) {
                return review(traits, args, context, picked, chosenApps).input;
            },
    });
}

QString stageTitle(lib::Applier::Stage stage) {
    using Stage = lib::Applier::Stage;
    switch (stage) {
    case Stage::PreInstallHooks:
        return u"Running pre-install hooks..."_s;
    case Stage::PreUpdateHooks:
        return u"Running pre-update hooks..."_s;
    case Stage::PreDisableHooks:
        return u"Running pre-disable hooks..."_s;
    case Stage::PreEnableHooks:
        return u"Running pre-enable hooks..."_s;
    case Stage::PrePackagesHooks:
        return u"Running pre-packages hooks..."_s;
    case Stage::InstallHelpers:
        return u"Installing AUR helper..."_s;
    case Stage::InstallPackages:
        return u"Installing packages..."_s;
    case Stage::RemovePackages:
        return u"Removing packages..."_s;
    case Stage::PostPackagesHooks:
        return u"Running post-packages hooks..."_s;
    case Stage::PreFilesHooks:
        return u"Running pre-files hooks..."_s;
    case Stage::InstallFiles:
        return u"Installing configs..."_s;
    case Stage::PostFilesHooks:
        return u"Running post-files hooks..."_s;
    case Stage::PostDisableHooks:
        return u"Running post-disable hooks..."_s;
    case Stage::PostEnableHooks:
        return u"Running post-enable hooks..."_s;
    case Stage::PostInstallHooks:
        return u"Running post-install hooks..."_s;
    case Stage::PostUpdateHooks:
        return u"Running post-update hooks..."_s;
    }
    Q_UNREACHABLE_RETURN({});
}

void runApplier(lib::Plan plan, const Context& context, packages::Mode mode, lib::Applier::Phase phase) {
    auto* applier = new lib::Applier(std::move(plan), context.source, context.state, context.backend, mode, phase);

    QEventLoop loop;
    bool done = false;
    bool ok = false;
    QString error;
    QObject::connect(applier, &lib::Applier::stepStarted, &loop, [](lib::Applier::Stage stage) {
        output::log(stageTitle(stage));
    });
    QObject::connect(applier, &lib::Applier::message, &loop, &output::info);
    QObject::connect(applier, &lib::Applier::finished, &loop, [&](bool finishedOk, const QString& finishedError) {
        done = true;
        ok = finishedOk;
        error = finishedError;
        loop.quit();
    });

    applier->start();
    if (!done)
        loop.exec();
    applier->deleteLater();

    if (!ok)
        throw std::runtime_error(error.toStdString());
}

void applyDecision(
    const Traits& traits, const Args& args, packages::Mode mode, const Context& context, tui::FlowResult decision) {
    if (traits.backup && !args.noBackup && decision.choices.backup) {
        output::log(u"Backing up files to %1..."_s.arg(k_backupArchive));
        lib::backupFiles(filesToBackup(decision.plan, decision.apps), backupArchive());
    }

    // Do system upgrade
    if (decision.choices.upgrade) {
        output::log(u"Upgrading system packages..."_s);
        waitForTransaction(context.backend->upgrade());
    }

    if (decision.choices.flatpakUpgrade) {
        QStringList installations;
        for (const auto& update : context.flatpakCheck.updates) {
            if (!installations.contains(update.installation))
                installations << update.installation;
        }
        if (!installations.isEmpty()) {
            output::log(u"Upgrading Flatpak packages..."_s);
            flatpak::upgrade(mode, installations);
        }
    }

    lib::saveState(context.state);

    // Overwrite plan file changes based on user choices
    const auto split = std::ranges::stable_partition(
        decision.plan.conflicts, [&overwrite = decision.choices.conflictsToOverwrite](const lib::FileChange& change) {
            return !overwrite.contains(change.dest);
        });
    decision.plan.place.append({ split.begin(), split.end() });
    decision.plan.conflicts.erase(split.begin(), split.end());

    // Actually apply the changes
    runApplier(std::move(decision.plan), context, mode, traits.phase);

    lib::saveConfig(decision.config);
    for (auto it = decision.apps.cbegin(); it != decision.apps.cend(); ++it)
        config::Config::instance().setValue(u"apps."_s + it.key(), QJsonArray::fromStringList(it.value()));

    for (const auto& line : traits.done)
        output::info(line);
}

void saveMigration(const Context& context) {
    if (!context.migrated)
        return;
    if (!context.existingConfig)
        throw std::logic_error("migrated without a config");

    lib::saveState(context.state);
    lib::saveConfig(*context.existingConfig);
    output::info(u"Migrated the existing install to the new config format"_s);
}

int doRun(Command command, const Args& args) {
    const auto& traits = traitsFor(command);
    const auto interactive = tui::interactive(args.noConfirm);

    // Print greeting if not interactive
    if (!traits.greeting.isEmpty() && !interactive) {
        for (const auto& line : traits.greeting)
            output::info(line);
    }

    const auto mode = args.noConfirm ? packages::Mode::TerminalNoConfirm : packages::Mode::Terminal;
    const auto context = getContext(traits, args, mode, interactive);

    std::optional<Review> reviewed;
    if (!interactive || (traits.readExisting && traits.pullDots))
        reviewed = review(traits, args, context, context.initialConfig);

    if (traits.readExisting && traits.pullDots && tui::ReviewModel(reviewed->input).nothingToDo() &&
        context.unchanged(context.initialConfig)) {
        saveMigration(context);
        output::info(u"Already up to date."_s);
        return 0;
    }

    auto decision = interactive ? decideInteractive(traits, args, context) : decideByDefaults(context, *reviewed);
    if (!decision) {
        output::info(u"Aborted."_s);
        return 0;
    }

    decision->plan.packagesToKeep = decision->choices.packagesToKeep;
    if (traits.readExisting && decision->plan.isEmpty() && decision->apps.isEmpty() && !decision->choices.upgrade &&
        !decision->choices.flatpakUpgrade && context.unchanged(decision->config)) {
        saveMigration(context);
        output::info(u"Nothing to do."_s);
        return 0;
    }

    applyDecision(traits, args, mode, context, std::move(*decision));
    return 0;
}

} // namespace

int run(Command command, const Args& args) {
    try {
        return doRun(command, args);
    } catch (const std::exception& e) {
        return common::printError(QString::fromUtf8(e.what()), false);
    }
}

} // namespace caelestia::cli::dots
