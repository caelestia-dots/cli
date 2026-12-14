#include <qcoreapplication.h>
#include <qdir.h>
#include <qeventloop.h>
#include <qfileinfo.h>
#include <qstandardpaths.h>
#include <qtextstream.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

#include "caelestia/dots/applier.hpp"
#include "caelestia/dots/backup.hpp"
#include "caelestia/dots/config.hpp"
#include "caelestia/dots/generator.hpp"
#include "caelestia/dots/legacy.hpp"
#include "caelestia/dots/manifest.hpp"
#include "caelestia/dots/plan.hpp"
#include "caelestia/dots/source.hpp"
#include "caelestia/dots/state.hpp"
#include "caelestia/packages/packages.hpp"
#include "common/error.hpp"
#include "common/output.hpp"
#include "tui/flow.hpp"
#include "tui/greeting.hpp"
#include "tui/reviewmodel.hpp"
#include "tui/theme.hpp"
#include "install.hpp"

namespace caelestia::cli::install {

using Qt::StringLiterals::operator""_s;
namespace output = common::output;

namespace {

struct Decisions {
    dots::Config config;
    dots::Plan plan;
    tui::ReviewChoices choices;
};

struct Migration {
    dots::Config config;
    dots::State state;
};

void printGreeting() {
    const auto lines = tui::installGreeting();
    for (const auto& line : lines)
        output::info(line);
}

void printDone() {
    output::info(u"All done! Caelestia has been installed."_s);
    output::info(u"A few things to finish up:"_s);
    output::info(u"  - A reboot is recommended for all changes to take effect"_s);
    output::info(u"  - Edit `~/.config/caelestia/hypr-vars.lua` to set default apps, keybinds and much more"_s);
    output::info(
        u"  - Edit `~/.config/caelestia/hypr-user.lua` to set your monitor layout and other Hyprland configs"_s);
    output::info(u"  - Run `caelestia update` later to pull in the latest changes"_s);
    output::info(u"Enjoy! For support (or to just hang out), join our Discord server: "
                 "https://caelestiashell.com/discord"_s);
}

dots::Manifest manifestAt(const dots::Source& source, const QString& revision) {
    return dots::parseManifest(source.textAt(revision, dots::k_manifestFile.toString()));
}

std::optional<dots::Manifest> tryManifestAt(const dots::Source& source, const QString& revision) {
    try {
        return manifestAt(source, revision);
    } catch (const dots::ManifestError&) {
        return std::nullopt;
    }
}

Migration migrateLegacyState(const dots::legacy::Install& legacyInstall) {
    dots::Source source(legacyInstall.source);
    source.ensure();
    const auto manifest = manifestAt(source, source.tip());
    return {
        .config = dots::legacy::migrateConfig(legacyInstall, manifest),
        .state = dots::legacy::migrateState(legacyInstall),
    };
}

void waitFor(const std::unique_ptr<packages::Transaction>& transaction) {
    QEventLoop loop;
    QObject::connect(transaction.get(), &packages::Transaction::outputLine, &loop, &output::info);
    QObject::connect(transaction.get(), &packages::Transaction::finished, &loop, &QEventLoop::quit);
    if (transaction->running())
        loop.exec();
    if (!transaction->succeeded())
        throw std::runtime_error(transaction->output().join(u'\n').toStdString());
}

void deletePath(const QString& path) {
    const QFileInfo info(path);
    const bool removed = info.isDir() && !info.isSymLink() ? QDir(path).removeRecursively() : QFile::remove(path);
    if (removed)
        output::info(u"Deleted %1"_s.arg(path));
    else
        output::warn(u"could not delete %1"_s.arg(path));
}

void overwriteConflicts(dots::Plan& plan, const QStringList& overwrite) {
    const auto split = std::ranges::stable_partition(plan.conflicts, [&overwrite](const dots::FileChange& change) {
        return !overwrite.contains(change.dest);
    });
    plan.place.append(QList<dots::FileChange>(split.begin(), split.end()));
    plan.conflicts.erase(split.begin(), split.end());
}

class Installer {
public:
    explicit Installer(const Args& args)
        : m_args(args)
        , m_interactive(tui::interactive(args.noConfirm))
        , m_mode(args.noConfirm ? packages::Mode::TerminalNoConfirm : packages::Mode::Terminal) {}

    void run() {
        if (!m_interactive)
            printGreeting();

        m_legacyDir = dots::legacy::detect();

        const auto available = packages::backends(m_mode, QCoreApplication::instance());
        m_backend = available.isEmpty() ? nullptr : available.first();

        std::optional<Migration> migration;
        if (const auto legacyInstall = dots::legacy::detectState())
            migration = migrateLegacyState(*legacyInstall);
        m_migrationPending = migration.has_value();

        const auto existing = migration ? std::optional(migration->config) : dots::loadConfig();
        m_source = std::make_shared<dots::Source>(existing ? existing->source : dots::SourceSpec{});
        output::log(u"Fetching dots repo..."_s);
        m_source->ensure();
        m_state = migration ? migration->state : dots::loadState();
        m_revision = chooseRevision();

        auto decisions = m_interactive ? decideInteractively(initialConfig(existing)) : decideByDefaults(existing);
        if (!decisions) {
            output::info(u"Aborted."_s);
            return;
        }
        decisions->plan.packagesToRemove = decisions->choices.packagesToRemove;
        if (!m_migrationPending && nothingToDo(*decisions, existing)) {
            output::info(u"Nothing to do."_s);
            return;
        }
        apply(*decisions);
        printDone();
    }

private:
    const Args& m_args;
    bool m_interactive;
    packages::Mode m_mode;
    QString m_legacyDir;
    packages::Backend* m_backend = nullptr;
    std::shared_ptr<dots::Source> m_source;
    dots::State m_state;
    bool m_migrationPending = false;
    dots::Manifest m_manifest;
    QString m_revision;
    dots::Validation m_validation;

    [[nodiscard]] bool hasMetaPackage() const {
        return m_backend != nullptr && !m_backend->lookup(dots::legacy::k_metaPackage.toString()).result().isEmpty();
    }

    QString chooseRevision() {
        const auto& applied = m_state.appliedRev;
        if (!applied.isEmpty() && m_source->hasRev(applied)) {
            if (auto manifest = tryManifestAt(*m_source, applied)) {
                m_manifest = std::move(*manifest);
                return applied;
            }
        }
        const auto tip = m_source->tip();
        m_manifest = manifestAt(*m_source, tip);
        return tip;
    }

    [[nodiscard]] dots::Overrides overrides() const {
        dots::Overrides result{
            .enable = m_args.enableComponents.value_or(QString()).split(u',', Qt::SkipEmptyParts),
            .disable = m_args.disableComponents.value_or(QString()).split(u',', Qt::SkipEmptyParts),
        };
        if (!m_args.aurHelper)
            return result;

        if (const auto* group = m_manifest.group(dots::k_aurHelperGroup.toString())) {
            for (const auto& member : group->members) {
                if (member.name != *m_args.aurHelper)
                    result.disable << member.name;
            }
        }
        result.enable << *m_args.aurHelper;
        return result;
    }

    [[nodiscard]] dots::Config initialConfig(const std::optional<dots::Config>& existing) const {
        if (existing)
            return *existing;
        const dots::Generator generator(m_manifest);
        if (m_args.aurHelper || m_args.enableComponents || m_args.disableComponents)
            return generator.fromOverrides(overrides());
        return generator.defaults();
    }

    [[nodiscard]] static bool nothingToDo(const Decisions& decisions, const std::optional<dots::Config>& existing) {
        return decisions.plan.isEmpty() && !decisions.choices.backup && !decisions.choices.clearLegacy &&
               existing == decisions.config;
    }

    tui::ReviewInput review(const dots::Config& config) {
        m_validation = dots::validate(m_manifest, config);
        auto plan = dots::plan(m_manifest, config, m_state, *m_source, m_revision, m_backend);

        const auto configDir = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation);
        const auto warnings = m_validation.errors + m_validation.warnings + plan.warnings;
        return {
            .plan = std::move(plan),
            .warnings = warnings,
            .offerBackup = QFileInfo::exists(configDir),
            .backupExists = QFileInfo::exists(dots::configBackupPath(configDir)),
            .offerLegacyClear = !m_legacyDir.isEmpty() || hasMetaPackage(),
        };
    }

    std::optional<Decisions> decideInteractively(const dots::Config& config) {
        const auto result = tui::runFlow({
            .title = u"Caelestia install"_s,
            .confirmLabel = u"Install"_s,
            .manifest = &m_manifest,
            .config = config,
            .start = tui::FlowOptions::Start::Configure,
            .splash = true,
            .greeting = tui::installGreeting(),
            .review =
                [this](const dots::Config& picked) {
                    return review(picked);
                },
        });
        if (!result)
            return std::nullopt;
        return Decisions{ .config = result->config, .plan = result->plan, .choices = result->choices };
    }

    std::optional<Decisions> decideByDefaults(const std::optional<dots::Config>& existing) {
        const auto config = initialConfig(existing);
        auto input = review(config);
        if (!m_validation.ok())
            throw std::runtime_error(m_validation.errors.join(u'\n').toStdString());

        input.plan.packagesToRemove.clear();
        const tui::ReviewModel model(input);
        QTextStream out(stdout);
        out << model.text().join(u'\n') << u'\n';
        return Decisions{ .config = config, .plan = input.plan, .choices = model.choices() };
    }

    void apply(Decisions decisions) {
        dots::saveConfig(decisions.config);
        if (m_migrationPending) {
            output::log(u"Migrating legacy install state..."_s);
            dots::saveState(m_state);
        }

        const auto warnings = dots::legacy::dereference(dots::legacy::symlinks(m_legacyDir));
        for (const auto& warning : warnings)
            output::warn(warning);

        if (decisions.choices.backup) {
            output::log(u"Backing up the config directory..."_s);
            dots::backupConfigDir();
        }

        overwriteConflicts(decisions.plan, decisions.choices.conflictsToOverwrite);
        runApplier(std::move(decisions.plan));

        if (decisions.choices.clearLegacy)
            clearLegacy();
    }

    void runApplier(dots::Plan plan) {
        auto* applier =
            new dots::Applier(std::move(plan), m_source, m_state, m_backend, m_mode, dots::Applier::Phase::Install);

        QEventLoop loop;
        bool done = false;
        bool ok = false;
        QString error;
        QObject::connect(applier, &dots::Applier::stepStarted, &loop, &output::log);
        QObject::connect(applier, &dots::Applier::message, &loop, &output::info);
        QObject::connect(applier, &dots::Applier::finished, &loop, [&](bool finishedOk, const QString& finishedError) {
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

    void clearLegacy() {
        output::log(u"Clearing the legacy installation..."_s);
        const auto paths = dots::legacy::toDelete(m_legacyDir);
        for (const auto& path : paths)
            deletePath(path);

        if (hasMetaPackage())
            waitFor(m_backend->remove({ dots::legacy::k_metaPackage.toString() }));
    }
};

} // namespace

int install(const Args& args, const parser::Context& /*context*/) {
    try {
        Installer(args).run();
    } catch (const std::exception& e) {
        return common::printError(QString::fromUtf8(e.what()), false);
    }
    return 0;
}

} // namespace caelestia::cli::install
