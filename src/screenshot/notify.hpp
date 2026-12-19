#pragma once

#include <qstring.h>

#include <caelestia/ipc/common.hpp>

namespace caelestia::cli::screenshot {

void notify(const QString& cachePath, const QString& savePath, bool copied, bool ok, bool showEdit = true);
void notifyFailed(const QString& summary, const QString& body);

bool saveCopy(const QString& cachePath, const QString& savePath);
int pickAndSave(const QString& cachePath, bool copied, bool quiet, bool json);
int annotateAndNotify(const QString& cachePath, bool quiet, bool json);

} // namespace caelestia::cli::screenshot
