#pragma once

#include <qstring.h>

namespace caelestia::cli::common::output {

void log(const QString& msg);
void info(const QString& msg);
void warn(const QString& msg);

} // namespace caelestia::cli::common::output
