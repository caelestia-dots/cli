#include "tui/reviewmodel.hpp"

#include <qstringbuilder.h>

#include <utility>

using Qt::StringLiterals::operator""_s;

namespace caelestia::cli::tui {

namespace {

QStringList destinations(const QList<dots::FileChange>& changes) {
    QStringList out;
    for (const auto& change : changes)
        out << change.dest;
    return out;
}

} // namespace

ReviewModel::ReviewModel(ReviewInput input)
    : m_input(std::move(input))
    , m_removals(m_input.plan.packagesToRemove)
    , m_backup(m_input.offerBackup && !m_input.backupExists)
    , m_clearLegacy(m_input.offerLegacyClear) {}

QList<ReviewSection> ReviewModel::sections() const {
    using Kind = ReviewSection::Kind;
    const auto& plan = m_input.plan;

    QStringList upgrades;
    for (const auto& update : m_input.systemUpdates)
        upgrades << u"%1 %2 -> %3"_s.arg(update.package.name, update.package.version, update.newVersion);

    const QList<ReviewSection> all{
        { .title = u"New components"_s, .lines = m_input.newComponents, .kind = Kind::Add },
        { .title = u"Components"_s, .lines = plan.enabled, .kind = Kind::Plain },
        { .title = u"Dots changes"_s, .lines = m_input.subjects, .kind = Kind::Plain },
        { .title = u"AUR helpers to build"_s, .lines = plan.aurHelpersToInstall, .kind = Kind::Add },
        { .title = u"Packages to install"_s, .lines = plan.packagesToInstall, .kind = Kind::Add },
        { .title = u"Packages to remove"_s, .lines = plan.packagesToRemove, .kind = Kind::Remove },
        { .title = u"Files to place"_s, .lines = destinations(plan.place), .kind = Kind::Add },
        { .title = u"Conflicts (written as .new)"_s, .lines = destinations(plan.conflicts), .kind = Kind::Warning },
        { .title = u"Files to delete"_s, .lines = plan.deletes, .kind = Kind::Remove },
        { .title = u"System upgrades"_s, .lines = upgrades, .kind = Kind::Plain },
        { .title = u"Warnings"_s, .lines = m_input.warnings, .kind = Kind::Warning },
    };

    QList<ReviewSection> out;
    for (const auto& section : all) {
        if (!section.lines.isEmpty())
            out << ReviewSection{
                .title = u"%1 (%2)"_s.arg(section.title).arg(section.lines.size()),
                .lines = section.lines,
                .kind = section.kind,
            };
    }
    return out;
}

QStringList ReviewModel::removable() const {
    return m_input.plan.packagesToRemove;
}

bool ReviewModel::removing(const QString& package) const {
    return m_removals.contains(package);
}

void ReviewModel::toggleRemoval(const QString& package) {
    if (!removable().contains(package))
        return;
    if (!m_removals.removeOne(package))
        m_removals << package;
}

bool ReviewModel::offersBackup() const {
    return m_input.offerBackup;
}

bool ReviewModel::backup() const {
    return m_backup;
}

void ReviewModel::toggleBackup() {
    if (m_input.offerBackup)
        m_backup = !m_backup;
}

bool ReviewModel::offersLegacyClear() const {
    return m_input.offerLegacyClear;
}

bool ReviewModel::clearLegacy() const {
    return m_clearLegacy;
}

void ReviewModel::toggleClearLegacy() {
    if (m_input.offerLegacyClear)
        m_clearLegacy = !m_clearLegacy;
}

bool ReviewModel::nothingToDo() const {
    return m_input.plan.isEmpty() && m_input.systemUpdates.isEmpty() && m_input.subjects.isEmpty() &&
           m_input.newComponents.isEmpty();
}

ReviewChoices ReviewModel::choices() const {
    QStringList removals;
    for (const auto& package : std::as_const(m_input.plan.packagesToRemove)) {
        if (removing(package))
            removals << package;
    }
    return { .packagesToRemove = removals, .backup = m_backup, .clearLegacy = m_clearLegacy };
}

QStringList ReviewModel::text() const {
    QStringList out;
    const auto all = sections();
    for (const auto& section : all) {
        if (!out.isEmpty())
            out << QString();
        out << section.title;
        for (const auto& line : section.lines)
            out << u"  "_s + line;
    }
    return out;
}

} // namespace caelestia::cli::tui
