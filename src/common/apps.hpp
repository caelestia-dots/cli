#pragma once

#include <qhash.h>
#include <qstring.h>
#include <qstringlist.h>

namespace caelestia::cli::common {

[[nodiscard]] QStringList appNames();

// Configured argv of the named app, empty for an unknown name
[[nodiscard]] QStringList appArgv(const QString& name);

} // namespace caelestia::cli::common
