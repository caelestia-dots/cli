#pragma once

#include <qhash.h>
#include <qlist.h>
#include <qstring.h>
#include <qstringlist.h>

#include "caelestia/dots/config.hpp"
#include "caelestia/dots/manifest.hpp"

namespace caelestia::cli::tui {

class ConfigureModel {
public:
    // newMembers (group -> members) are flagged for the view
    ConfigureModel(dots::Manifest manifest, dots::Config initial, QHash<QString, QStringList> newMembers = {});

    [[nodiscard]] const QList<dots::Group>& groups() const;
    [[nodiscard]] static bool single(const dots::Group& group);
    [[nodiscard]] static QString limits(const dots::Group& group);
    [[nodiscard]] bool picked(const QString& group, const QString& member) const;
    [[nodiscard]] bool isNew(const QString& group, const QString& member) const;

    // Single groups replace the pick, others toggle. Refuses a change that
    // would exceed max, or drop a single group below min.
    bool toggle(const QString& group, const QString& member);

    [[nodiscard]] QString summary(const QString& group) const;
    [[nodiscard]] QStringList problems() const;
    [[nodiscard]] const dots::Config& config() const;

private:
    dots::Manifest m_manifest;
    dots::Config m_config;
    QHash<QString, QStringList> m_newMembers;
};

} // namespace caelestia::cli::tui
