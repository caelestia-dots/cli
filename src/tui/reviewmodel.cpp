#include "tui/reviewmodel.hpp"

#include <qfileinfo.h>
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

ReviewSection fileChanges(const dots::Plan& plan) {
    using Kind = ReviewSection::Kind;
    ReviewSection out{ .title = u"File changes"_s, .lines = {}, .kind = Kind::Plain };
    for (const auto& change : plan.place) {
        out.lines << change.dest;
        out.lineKinds << (QFileInfo::exists(change.dest) ? Kind::Modify : Kind::Add);
    }
    for (const auto& dest : plan.deletes) {
        out.lines << dest;
        out.lineKinds << Kind::Remove;
    }
    return out;
}

ReviewSection components(const ReviewInput& input) {
    using Kind = ReviewSection::Kind;
    const auto added = input.update ? input.newComponents : input.plan.enabled;
    ReviewSection out{ .title = u"Components"_s, .lines = added + input.removedComponents, .kind = Kind::Plain };
    out.lineKinds.fill(Kind::Add, added.size());
    out.lineKinds.resize(out.lines.size(), Kind::Remove);
    return out;
}

} // namespace

ReviewModel::ReviewModel(ReviewInput input)
    : m_input(std::move(input))
    , m_fileChanges(fileChanges(m_input.plan))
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
        components(m_input),
        { .title = u"Dots changes"_s, .lines = m_input.subjects, .kind = Kind::Plain },
        { .title = u"AUR helpers to build"_s, .lines = plan.aurHelpersToInstall, .kind = Kind::Add },
        { .title = u"Packages to install"_s, .lines = plan.packagesToInstall, .kind = Kind::Add },
        {
            .title = u"Packages to remove"_s,
            .lines = plan.packagesToRemove,
            .kind = Kind::Remove,
            .lineKinds = {},
            .toggleable = true,
        },
        m_fileChanges,
        { .title = u"Conflicts (written as .new)"_s, .lines = destinations(plan.conflicts), .kind = Kind::Warning },
        { .title = u"System upgrades"_s, .lines = upgrades, .kind = Kind::Plain },
        { .title = u"Warnings"_s, .lines = m_input.warnings, .kind = Kind::Warning },
    };

    QList<ReviewSection> out;
    for (auto section : all) {
        if (section.lines.isEmpty())
            continue;
        section.title = u"%1 (%2)"_s.arg(section.title).arg(section.lines.size());
        out << section;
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
           m_input.newComponents.isEmpty() && m_input.removedComponents.isEmpty();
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
