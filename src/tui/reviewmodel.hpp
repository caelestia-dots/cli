#pragma once

#include <qhash.h>
#include <qlist.h>
#include <qstring.h>
#include <qstringlist.h>
#include <qtypes.h>

#include <caelestia/dots/plan.hpp>
#include <caelestia/packages/packages.hpp>

namespace caelestia::cli::tui {

struct ReviewInput {
    dots::Plan plan;
    QList<packages::Update> systemUpdates;   // update only
    QStringList subjects;                    // update only
    QStringList newComponents;               // update only
    QStringList removedComponents;           // update only
    QStringList warnings;                    // validation + plan
    QHash<QString, QStringList> appChanges;  // App -> argv to write to config.json
    QHash<QString, QStringList> currentApps; // Configured argv per app before this run
    bool offerBackup = false;
    bool backupExists = false;
    bool update = false; // Lists only what changes: new components, changed default apps
};

struct ReviewChoices {
    QStringList packagesToRemove;
    QStringList conflictsToOverwrite; // the rest are written as .new
    bool backup = false;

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

    [[nodiscard]] bool nothingToDo() const;
    [[nodiscard]] ReviewChoices choices() const;
    [[nodiscard]] QStringList text() const;

private:
    ReviewInput m_input;
    ReviewSection m_fileChanges;
    QStringList m_removals;
    QStringList m_overwrites;
    bool m_backup;
};

} // namespace caelestia::cli::tui
