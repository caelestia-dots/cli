#include "tui/reviewmodel.hpp"

#include <qfileinfo.h>
#include <qstringbuilder.h>

#include <algorithm>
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

QStringList installs(const dots::Plan& plan) {
    auto out = plan.aurHelpersToInstall;
    for (const auto& package : plan.packagesToInstall) {
        if (!out.contains(package))
            out << package;
    }
    return out;
}

QStringList installNotes(const QStringList& packages, const QStringList& installed) {
    QStringList out;
    for (const auto& package : packages)
        out << (installed.contains(package) ? u"installed"_s : QString());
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

ReviewSection components(const dots::Plan& plan) {
    using Kind = ReviewSection::Kind;
    ReviewSection out{ .title = u"Components"_s, .lines = plan.newlyEnabled + plan.dropped, .kind = Kind::Plain };
    out.lineKinds.fill(Kind::Add, plan.newlyEnabled.size());
    out.lineKinds.resize(out.lines.size(), Kind::Remove);
    return out;
}

QString removalNote(const dots::KeyRemoval& removal) {
    switch (removal.action) {
    case dots::RemovalAction::Keep:
        return u"keep"_s;
    case dots::RemovalAction::Uninstall:
        return removal.optionalFor.isEmpty() ? u"remove"_s : u"remove · %1 optional"_s.arg(removal.optionalFor.size());
    case dots::RemovalAction::MarkAsDependency:
        break;
    }
    const auto more = removal.requiredBy.size() - 1;
    return u"mark as dep · needed by "_s % removal.requiredBy.value(0) % (more > 0 ? u" +%1"_s.arg(more) : QString());
}

QStringList flatpakLines(const QList<FlatpakUpdate>& updates) {
    QStringList out;
    for (const auto& update : updates) {
        auto line = update.application;
        if (!update.version.isEmpty() && !update.newVersion.isEmpty())
            line += u" %1 -> %2"_s.arg(update.version, update.newVersion);
        else if (!update.newVersion.isEmpty())
            line += u" "_s + update.newVersion;
        else if (!update.version.isEmpty())
            line += u" "_s + update.version;
        if (update.installation == u"user"_s)
            line += u" (user)"_s;
        out << line;
    }
    return out;
}

QStringList appLines(const ReviewInput& input) {
    QStringList out;
    for (auto it = input.appChanges.cbegin(); it != input.appChanges.cend(); ++it) {
        const auto old = input.currentApps.value(it.key()).join(u' ');
        const auto now = it.value().join(u' ');
        out << (old.isEmpty() ? u"%1: %2"_s.arg(it.key(), now) : u"%1: %2 -> %3"_s.arg(it.key(), old, now));
    }
    out.sort();
    return out;
}

} // namespace

ReviewModel::ReviewModel(ReviewInput input)
    : m_input(std::move(input))
    , m_fileChanges(fileChanges(m_input.plan))
    , m_removals(m_input.plan.packagesToRemove)
    , m_offersBackup(std::ranges::any_of(m_input.backupFiles,
          [](const QString& file) {
              return QFileInfo::exists(file);
          }))
    , m_backup(m_offersBackup)
    , m_upgrade(offersUpgrade())
    , m_flatpakUpgrade(offersFlatpakUpgrade()) {}

QList<ReviewSection> ReviewModel::sections() const {
    using Kind = ReviewSection::Kind;
    const auto& plan = m_input.plan;

    QStringList upgrades;
    if (m_upgrade) {
        for (const auto& update : m_input.systemUpdates)
            upgrades << u"%1 %2 -> %3"_s.arg(update.package.name, update.package.version, update.newVersion);
    }
    const auto flatpakUpdates = m_flatpakUpgrade ? flatpakLines(m_input.flatpakUpdates) : QStringList{};

    const QList<ReviewSection> all{
        components(plan),
        { .title = u"Dots changes"_s, .lines = m_input.subjects, .kind = Kind::Plain },
        {
            .title = u"Packages to install"_s,
            .lines = installs(plan),
            .kind = Kind::Add,
            .lineKinds = {},
            .notes = installNotes(installs(plan), m_input.installedPackages),
        },
        {
            .title = u"Packages to remove"_s,
            .lines = plan.packagesToRemove,
            .kind = Kind::Remove,
            .lineKinds = {},
            .notes = removalNotes(),
            .toggle = ReviewSection::Toggle::Removal,
        },
        { .title = u"Default apps"_s, .lines = appLines(m_input), .kind = Kind::Plain },
        m_fileChanges,
        {
            .title = u"Overwrite conflicts"_s,
            .lines = destinations(plan.conflicts),
            .kind = Kind::Warning,
            .lineKinds = {},
            .toggle = ReviewSection::Toggle::Overwrite,
        },
        { .title = u"System upgrades"_s, .lines = upgrades, .kind = Kind::Plain },
        { .title = u"Flatpak updates"_s, .lines = flatpakUpdates, .kind = Kind::Plain },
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

QStringList ReviewModel::removalNotes() const {
    auto plan = m_input.plan;
    plan.packagesToKeep = choices().packagesToKeep;
    const auto removals = dots::removals(plan);
    QStringList out;
    for (const auto& key : std::as_const(plan.packagesToRemove))
        out << removalNote(removals.keys.value(key));
    return out;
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

bool ReviewModel::overwriting(const QString& dest) const {
    return m_overwrites.contains(dest);
}

void ReviewModel::toggleOverwrite(const QString& dest) {
    if (!destinations(m_input.plan.conflicts).contains(dest))
        return;
    if (!m_overwrites.removeOne(dest))
        m_overwrites << dest;
}

bool ReviewModel::offersBackup() const {
    return m_offersBackup;
}

bool ReviewModel::backup() const {
    return m_backup;
}

void ReviewModel::toggleBackup() {
    if (offersBackup())
        m_backup = !m_backup;
}

bool ReviewModel::warnsBackupOverwrite() const {
    return m_input.backupExists && m_backup;
}

bool ReviewModel::offersUpgrade() const {
    return !m_input.systemUpdates.isEmpty();
}

bool ReviewModel::upgrade() const {
    return m_upgrade;
}

void ReviewModel::toggleUpgrade() {
    if (offersUpgrade())
        m_upgrade = !m_upgrade;
}

bool ReviewModel::offersFlatpakUpgrade() const {
    return !m_input.flatpakUpdates.isEmpty();
}

bool ReviewModel::flatpakUpgrade() const {
    return m_flatpakUpgrade;
}

void ReviewModel::toggleFlatpakUpgrade() {
    if (offersFlatpakUpgrade())
        m_flatpakUpgrade = !m_flatpakUpgrade;
}

bool ReviewModel::nothingToDo() const {
    return m_input.plan.isEmpty() && m_input.systemUpdates.isEmpty() && m_input.flatpakUpdates.isEmpty() &&
           m_input.subjects.isEmpty() && m_input.appChanges.isEmpty();
}

ReviewChoices ReviewModel::choices() const {
    QStringList kept;
    for (const auto& package : std::as_const(m_input.plan.packagesToRemove)) {
        if (!removing(package))
            kept << package;
    }
    QStringList overwrites;
    for (const auto& change : std::as_const(m_input.plan.conflicts)) {
        if (overwriting(change.dest))
            overwrites << change.dest;
    }
    return {
        .packagesToKeep = kept,
        .conflictsToOverwrite = overwrites,
        .backup = m_backup,
        .upgrade = m_upgrade,
        .flatpakUpgrade = m_flatpakUpgrade,
    };
}

QStringList ReviewModel::text() const {
    QStringList out;
    const auto all = sections();
    for (const auto& section : all) {
        if (!out.isEmpty())
            out << QString();
        out << section.title;
        for (qsizetype i = 0; i < section.lines.size(); i++) {
            const auto note = section.notes.value(i);
            out << u"  "_s + section.lines.at(i) + (note.isEmpty() ? QString() : u" ("_s + note + u")"_s);
        }
    }
    return out;
}

} // namespace caelestia::cli::tui
