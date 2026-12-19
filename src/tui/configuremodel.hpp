#pragma once

#include <qhash.h>
#include <qlist.h>
#include <qset.h>
#include <qstring.h>
#include <qstringlist.h>

#include <caelestia/dots/config.hpp>
#include <caelestia/dots/manifest.hpp>

namespace caelestia::cli::tui {

class ConfigureModel {
public:
    // newMembers (group -> members) are flagged for the view; currentApps
    // (configured argv per app) preselects each group's default
    ConfigureModel(dots::Manifest manifest, dots::Config initial, QHash<QString, QStringList> newMembers = {},
        QHash<QString, QStringList> currentApps = {});

    [[nodiscard]] const QList<dots::Group>& groups() const;
    [[nodiscard]] static bool single(const dots::Group& group);
    [[nodiscard]] static QString limits(const dots::Group& group);
    [[nodiscard]] bool picked(const QString& group, const QString& member) const;
    [[nodiscard]] bool isNew(const QString& group, const QString& member) const;

    // Single groups replace the pick, others toggle. Refuses a change that
    // would exceed max, or drop a single group below min.
    bool toggle(const QString& group, const QString& member);

    // The picked member marked as the group's default, or empty when the
    // group has no app or fewer than two picked members with exec.
    [[nodiscard]] QString defaultMember(const QString& group) const;
    bool setDefault(const QString& group, const QString& member);
    // App -> argv for the defaults the user marked
    [[nodiscard]] QHash<QString, QStringList> chosenApps() const;

    [[nodiscard]] QStringList problems() const;
    [[nodiscard]] const dots::Config& config() const;

private:
    dots::Manifest m_manifest;
    dots::Config m_config;
    QHash<QString, QStringList> m_newMembers;
    QHash<QString, QStringList> m_currentApps;
    QHash<QString, QString> m_defaults;
    QSet<QString> m_chosen;

    [[nodiscard]] QList<const dots::Component*> execMembers(const dots::Group& group) const;
    void refreshDefault(const dots::Group& group);
};

} // namespace caelestia::cli::tui
