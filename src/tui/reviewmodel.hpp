#pragma once

#include <qhash.h>
#include <qlist.h>
#include <qstring.h>
#include <qstringlist.h>
#include <qtypes.h>

#include <caelestia/dots/plan.hpp>
#include <caelestia/packages/packages.hpp>

namespace caelestia::cli::tui {

struct FlatpakUpdate {
    QString application;
    QString version;
    QString newVersion;
    QString installation;

    bool operator==(const FlatpakUpdate&) const = default;
};

struct ReviewInput {
    dots::Plan plan;
    QStringList installedPackages; // Of plan.packagesToInstall, already installed
    QList<packages::Update> systemUpdates;
    QList<FlatpakUpdate> flatpakUpdates;
    QStringList subjects;
    QStringList warnings;                    // validation + plan
    QHash<QString, QStringList> appChanges;  // App -> argv to write to config.json
    QHash<QString, QStringList> currentApps; // Configured argv per app before this run
    QStringList backupFiles;
    bool backupExists = false;
};

struct ReviewChoices {
    QStringList packagesToKeep;       // Dropped from dots but left installed as explicit
    QStringList conflictsToOverwrite; // the rest are written as .new
    bool backup = false;
    bool upgrade = false;
    bool flatpakUpgrade = false;

    bool operator==(const ReviewChoices&) const = default;
};

struct ReviewSection {
    enum class Kind : quint8 {
        Plain,
        Add,
        Modify,
        Remove,
        Warning,
    };

    enum class Toggle : quint8 {
        None,
        Removal,
        Overwrite,
    };

    QString title;
    QStringList lines;
    Kind kind;
    QList<Kind> lineKinds = {}; // per line, overriding kind
    QStringList notes = {};     // per line
    Toggle toggle = Toggle::None;
};

class ReviewModel {
public:
    explicit ReviewModel(ReviewInput input);

    // empty sections are omitted
    [[nodiscard]] QList<ReviewSection> sections() const;
    [[nodiscard]] QStringList removable() const;
    [[nodiscard]] bool removing(const QString& package) const;
    void toggleRemoval(const QString& package);
    [[nodiscard]] bool overwriting(const QString& dest) const;
    void toggleOverwrite(const QString& dest);

    [[nodiscard]] bool offersBackup() const;
    [[nodiscard]] bool backup() const;
    void toggleBackup();
    [[nodiscard]] bool warnsBackupOverwrite() const;

    [[nodiscard]] bool offersUpgrade() const;
    [[nodiscard]] bool upgrade() const;
    void toggleUpgrade();

    [[nodiscard]] bool offersFlatpakUpgrade() const;
    [[nodiscard]] bool flatpakUpgrade() const;
    void toggleFlatpakUpgrade();

    [[nodiscard]] bool nothingToDo() const;
    [[nodiscard]] ReviewChoices choices() const;
    [[nodiscard]] QStringList text() const;

private:
    [[nodiscard]] QStringList removalNotes() const;

    ReviewInput m_input;
    ReviewSection m_fileChanges;
    QStringList m_removals;
    QStringList m_overwrites;
    bool m_offersBackup;
    bool m_backup;
    bool m_upgrade;
    bool m_flatpakUpgrade;
};

} // namespace caelestia::cli::tui
