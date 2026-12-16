#include <qtextstream.h>

#include <caelestia/dots/applier.hpp>
#include <caelestia/dots/check.hpp>
#include <caelestia/dots/config.hpp>
#include <caelestia/dots/generator.hpp>
#include <caelestia/dots/legacy.hpp>
#include <caelestia/dots/plan.hpp>
#include <caelestia/dots/state.hpp>
#include <caelestia/packages/packages.hpp>

#include <optional>
#include <stdexcept>
#include <utility>

#include "common/apps.hpp"
#include "common/dots.hpp"
#include "common/error.hpp"
#include "common/future.hpp"
#include "common/output.hpp"
#include "tui/flow.hpp"
#include "tui/reviewmodel.hpp"
#include "tui/theme.hpp"
#include "update.hpp"

namespace caelestia::cli::update {

using Qt::StringLiterals::operator""_s;
namespace output = common::output;

namespace {

QStringList sorted(QStringList list) {
    list.sort();
    return list;
}

class Updater {
public:
    explicit Updater(const Args& args)
        : m_interactive(tui::interactive(args.noConfirm))
        , m_mode(args.noConfirm ? packages::Mode::TerminalNoConfirm : packages::Mode::Terminal) {}

    int run() {
        auto config = dots::loadConfig();
        if (!config)
            config = migrateLegacy();
        if (!config || dots::loadState().appliedRev.isEmpty())
            return common::printError(u"dots not installed yet. Run `caelestia install` first."_s, false);

        m_config = std::move(*config);
        m_backend = common::firstBackend(m_mode);

        output::log(u"Checking for updates..."_s);
        const auto checkFuture = dots::checkForUpdates(m_config, m_backend);
        if (m_backend)
            m_systemCheck = common::await(m_backend->updates(true));
        m_check = common::await(checkFuture);

        m_manifest = common::manifestAt(*m_check.source, m_check.tipRev);
        const auto resolved = dots::Generator(m_manifest).resolve(m_check.reconcile, m_config);
        collectComponents();
        m_currentApps = common::appArgvs(common::appKeys(m_manifest));

        auto input = review(resolved);
        if (tui::ReviewModel(input).nothingToDo()) {
            output::info(u"Already up to date."_s);
            return 0;
        }

        const auto decision = m_interactive ? decideInteractively(resolved) : decideByDefaults(std::move(input));
        if (!decision) {
            output::info(u"Aborted."_s);
            return 0;
        }

        apply(*decision);
        return 0;
    }

private:
    struct Decision {
        dots::Config config;
        dots::Plan plan;
        tui::ReviewChoices choices;
        QHash<QString, QStringList> apps;
    };

    bool m_interactive;
    packages::Mode m_mode;
    packages::Backend* m_backend = nullptr;
    dots::Config m_config;
    packages::UpdateCheck m_systemCheck;
    dots::CheckResult m_check;
    dots::Manifest m_manifest;
    dots::Validation m_validation;
    QHash<QString, QStringList> m_newMembers;
    QHash<QString, QStringList> m_currentApps;
    QStringList m_removedComponents;

    static std::optional<dots::Config> migrateLegacy() {
        const auto legacyInstall = dots::legacy::detectState();
        if (!legacyInstall)
            return std::nullopt;

        output::log(u"Migrating legacy install state..."_s);
        const auto migration = common::migrateLegacy(*legacyInstall);
        dots::saveConfig(migration.config);
        dots::saveState(migration.state);
        return migration.config;
    }

    void collectComponents() {
        const auto& reconcile = m_check.reconcile;
        for (const auto& group : reconcile.newGroups)
            m_newMembers.insert(group.name, sorted(group.defaults.values()));
        for (auto it = reconcile.newMembers.cbegin(); it != reconcile.newMembers.cend(); ++it)
            m_newMembers[it.key()] += it.value();

        for (const auto& values : reconcile.removedMembers)
            m_removedComponents += values;
        for (const auto& group : reconcile.removedGroups)
            m_removedComponents += sorted(m_config.groups.value(group).values());
    }

    [[nodiscard]] QStringList newComponents(const dots::Config& config) const {
        QStringList out;
        for (auto it = m_newMembers.cbegin(); it != m_newMembers.cend(); ++it) {
            const auto& picks = config.groups.value(it.key());
            for (const auto& member : it.value()) {
                if (picks.contains(member))
                    out << member;
            }
        }
        return sorted(out);
    }

    tui::ReviewInput review(const dots::Config& config, const QHash<QString, QStringList>& chosenApps = {}) {
        m_validation = dots::validate(m_manifest, config);
        auto plan = dots::plan(m_manifest, config, m_check.state, *m_check.source, m_check.tipRev, m_backend);
        const auto warnings = m_validation.errors + m_validation.warnings + plan.warnings + m_systemCheck.warnings;
        return {
            .plan = std::move(plan),
            .systemUpdates = m_systemCheck.updates,
            .subjects = m_check.subjects,
            .newComponents = newComponents(config),
            .removedComponents = m_removedComponents,
            .warnings = warnings,
            .appChanges = common::appChanges(m_manifest, config, m_currentApps, chosenApps),
            .currentApps = m_currentApps,
            .update = true,
        };
    }

    std::optional<Decision> decideInteractively(const dots::Config& resolved) {
        const auto result = tui::runFlow({
            .title = u"Caelestia update"_s,
            .confirmLabel = u"Update"_s,
            .manifest = &m_manifest,
            .config = resolved,
            .newMembers = m_newMembers,
            .currentApps = m_currentApps,
            .start = tui::FlowOptions::Start::Review,
            .review =
                [this](const dots::Config& picked, const QHash<QString, QStringList>& chosenApps) {
                    return review(picked, chosenApps);
                },
        });
        if (!result)
            return std::nullopt;
        return Decision{
            .config = result->config,
            .plan = result->plan,
            .choices = result->choices,
            .apps = result->apps,
        };
    }

    std::optional<Decision> decideByDefaults(tui::ReviewInput input) {
        if (!m_validation.ok())
            throw std::runtime_error(m_validation.errors.join(u'\n').toStdString());

        input.plan.packagesToRemove.clear();
        const auto config = dots::Generator(m_manifest).resolve(m_check.reconcile, m_config);
        const tui::ReviewModel model(input);
        QTextStream out(stdout);
        out << model.text().join(u'\n') << u'\n';
        return Decision{
            .config = config,
            .plan = input.plan,
            .choices = model.choices(),
            .apps = input.appChanges,
        };
    }

    void apply(Decision decision) {
        if (decision.config != m_config)
            dots::saveConfig(decision.config);
        common::writeApps(decision.apps);

        if (!m_systemCheck.updates.isEmpty()) {
            output::log(u"Upgrading system packages..."_s);
            common::waitFor(m_backend->upgrade());
        }

        decision.plan.packagesToRemove = decision.choices.packagesToRemove;
        common::overwriteConflicts(decision.plan, decision.choices.conflictsToOverwrite);
        const auto written = decision.plan.conflicts.size() + decision.plan.deletedChanged.size();
        const auto removed = decision.plan.deletes.size();

        if (!decision.plan.isEmpty() || m_check.tipRev != m_check.appliedRev) {
            common::runApplier(std::move(decision.plan), m_check.source, m_check.state, m_backend, m_mode,
                dots::Applier::Phase::Update);
        }

        output::info(u"Update complete."_s);
        if (written > 0)
            output::info(u"%1 file(s) written as .new next to your edited copies"_s.arg(written));
        if (removed > 0)
            output::info(u"%1 file(s) removed"_s.arg(removed));
    }
};

} // namespace

int update(const Args& args, const parser::Context& /*context*/) {
    try {
        return Updater(args).run();
    } catch (const std::exception& e) {
        return common::printError(QString::fromUtf8(e.what()), false);
    }
}

} // namespace caelestia::cli::update
