#pragma once

#include <qhash.h>
#include <qstring.h>
#include <qstringlist.h>

namespace caelestia::cli::common {

[[nodiscard]] QStringList appNames();

// Configured argv of the named app, empty for an unknown name
[[nodiscard]] QStringList appArgv(const QString& name);

// appArgv for multiple keys, unknown keys are absent
[[nodiscard]] QHash<QString, QStringList> appArgvs(const QStringList& keys);

void writeApps(const QHash<QString, QStringList>& apps);

} // namespace caelestia::cli::common
