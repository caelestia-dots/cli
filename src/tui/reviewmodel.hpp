#pragma once

#include <qlist.h>
#include <qstring.h>
#include <qstringlist.h>
#include <qtypes.h>

#include "caelestia/dots/plan.hpp"
#include "caelestia/packages/packages.hpp"

namespace caelestia::cli::tui {

struct ReviewInput {
    dots::Plan plan;
    QList<packages::Update> systemUpdates; // update only
    QStringList subjects;                  // update only
    QStringList newComponents;             // update only
    QStringList removedComponents;         // update only
    QStringList warnings;                  // validation + plan
    bool offerBackup = false;
    bool backupExists = false;
    bool offerLegacyClear = false;
    bool update = false; // lists newComponents instead of every enabled one
};

struct ReviewChoices {
    QStringList packagesToRemove;
    bool backup = false;
    bool clearLegacy = false;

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

    QString title;
    QStringList lines;
    Kind kind;
    QList<Kind> lineKinds = {}; // per line, overriding kind
    bool toggleable = false;
};

class ReviewModel {
public:
    explicit ReviewModel(ReviewInput input);

    // empty sections are omitted
    [[nodiscard]] QList<ReviewSection> sections() const;
    [[nodiscard]] QStringList removable() const;
    [[nodiscard]] bool removing(const QString& package) const;
    void toggleRemoval(const QString& package);

    [[nodiscard]] bool offersBackup() const;
    [[nodiscard]] bool backup() const;
    void toggleBackup();
    [[nodiscard]] bool offersLegacyClear() const;
    [[nodiscard]] bool clearLegacy() const;
    void toggleClearLegacy();

    [[nodiscard]] bool nothingToDo() const;
    [[nodiscard]] ReviewChoices choices() const;
    [[nodiscard]] QStringList text() const;

private:
    ReviewInput m_input;
    ReviewSection m_fileChanges;
    QStringList m_removals;
    bool m_backup;
    bool m_clearLegacy;
};

} // namespace caelestia::cli::tui
