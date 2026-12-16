#include <qfileinfo.h>
#include <qstandardpaths.h>
#include <qtextstream.h>

#include <caelestia/dots/applier.hpp>
#include <caelestia/dots/backup.hpp>
#include <caelestia/dots/config.hpp>
#include <caelestia/dots/generator.hpp>
#include <caelestia/dots/legacy.hpp>
#include <caelestia/dots/manifest.hpp>
#include <caelestia/dots/plan.hpp>
#include <caelestia/dots/source.hpp>
#include <caelestia/dots/state.hpp>
#include <caelestia/packages/packages.hpp>

#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

#include "common/apps.hpp"
#include "common/dots.hpp"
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
    QHash<QString, QStringList> apps;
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
    output::info(u"  - Edit `~/.config/caelestia/config.json` to configure your default apps"_s);
    output::info(u"  - Edit `~/.config/caelestia/hypr-vars.lua` to change keybinds to your liking"_s);
    output::info(
        u"  - Edit `~/.config/caelestia/hypr-user.lua` to set your monitor layout and other Hyprland configs"_s);
    output::info(u"  - Run `caelestia update` later to pull in the latest changes"_s);
    output::info(u"Enjoy! For support (or to just hang out), join our Discord server: "
                 "https://caelestiashell.com/discord"_s);
}

std::optional<dots::Manifest> tryManifestAt(const dots::Source& source, const QString& revision) {
    try {
        return common::manifestAt(source, revision);
    } catch (const dots::ManifestError&) {
        return std::nullopt;
    }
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

        m_backend = common::firstBackend(m_mode);

        std::optional<common::LegacyMigration> migration;
        if (const auto legacyInstall = dots::legacy::detectState())
            migration = common::migrateLegacy(*legacyInstall);
        m_migrationPending = migration.has_value();

        const auto existing = migration ? std::optional(migration->config) : dots::loadConfig();
        m_source = std::make_shared<dots::Source>(existing ? existing->source : dots::SourceSpec{});
        output::log(u"Fetching dots repo..."_s);
        m_source->ensure();
        m_state = migration ? migration->state : dots::loadState();
        m_revision = chooseRevision();
        m_currentApps = common::appArgvs(common::appKeys(m_manifest));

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
    packages::Backend* m_backend = nullptr;
    std::shared_ptr<dots::Source> m_source;
    dots::State m_state;
    bool m_migrationPending = false;
    dots::Manifest m_manifest;
    QString m_revision;
    dots::Validation m_validation;
    QHash<QString, QStringList> m_currentApps;

    QString chooseRevision() {
        const auto& applied = m_state.appliedRev;
        if (!applied.isEmpty() && m_source->hasRev(applied)) {
            if (auto manifest = tryManifestAt(*m_source, applied)) {
                m_manifest = std::move(*manifest);
                return applied;
            }
        }
        const auto tip = m_source->tip();
        m_manifest = common::manifestAt(*m_source, tip);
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
        return decisions.plan.isEmpty() && !decisions.choices.backup && decisions.apps.isEmpty() &&
               existing == decisions.config;
    }

    tui::ReviewInput review(const dots::Config& config, const QHash<QString, QStringList>& chosenApps = {}) {
        m_validation = dots::validate(m_manifest, config);
        auto plan = dots::plan(m_manifest, config, m_state, *m_source, m_revision, m_backend);

        const auto configDir = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation);
        const auto warnings = m_validation.errors + m_validation.warnings + plan.warnings;
        return {
            .plan = std::move(plan),
            .warnings = warnings,
            .appChanges = common::appChanges(m_manifest, config, m_currentApps, chosenApps),
            .currentApps = m_currentApps,
            .offerBackup = QFileInfo::exists(configDir),
            .backupExists = QFileInfo::exists(dots::configBackupPath(configDir)),
        };
    }

    std::optional<Decisions> decideInteractively(const dots::Config& config) {
        const auto result = tui::runFlow({
            .title = u"Caelestia install"_s,
            .confirmLabel = u"Install"_s,
            .manifest = &m_manifest,
            .config = config,
            .currentApps = m_currentApps,
            .start = tui::FlowOptions::Start::Configure,
            .splash = true,
            .greeting = tui::installGreeting(),
            .review =
                [this](const dots::Config& picked, const QHash<QString, QStringList>& chosenApps) {
                    return review(picked, chosenApps);
                },
        });
        if (!result)
            return std::nullopt;
        return Decisions{
            .config = result->config,
            .plan = result->plan,
            .choices = result->choices,
            .apps = result->apps,
        };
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
        return Decisions{
            .config = config,
            .plan = input.plan,
            .choices = model.choices(),
            .apps = input.appChanges,
        };
    }

    void apply(Decisions decisions) {
        dots::saveConfig(decisions.config);
        common::writeApps(decisions.apps);
        if (m_migrationPending) {
            output::log(u"Migrating legacy install state..."_s);
            dots::saveState(m_state);
        }

        if (decisions.choices.backup) {
            output::log(u"Backing up the config directory..."_s);
            dots::backupConfigDir();
        }

        common::overwriteConflicts(decisions.plan, decisions.choices.conflictsToOverwrite);
        common::runApplier(
            std::move(decisions.plan), m_source, m_state, m_backend, m_mode, dots::Applier::Phase::Install);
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
