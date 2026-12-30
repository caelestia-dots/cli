#pragma once

#include <qlist.h>
#include <qstring.h>
#include <qstringlist.h>

#include <caelestia/packages/packages.hpp>

namespace caelestia::cli::dots::flatpak {

struct Update {
    QString application;
    QString version;
    QString newVersion;
    QString installation;

    bool operator==(const Update&) const = default;
};

struct UpdateCheck {
    QList<Update> updates;
    QStringList warnings;

    bool operator==(const UpdateCheck&) const = default;
};

[[nodiscard]] bool available();
[[nodiscard]] UpdateCheck check();
void upgrade(packages::Mode mode, const QStringList& installations);

} // namespace caelestia::cli::dots::flatpak
