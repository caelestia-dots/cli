#include "apps.hpp"

#include <qstringview.h>

#include <caelestia/config/config.hpp>

#include <algorithm>
#include <array>
#include <utility>

namespace caelestia::cli::common {

namespace {

using Getter = QStringList (config::ConfigApps::*)() const;

constexpr auto k_apps = std::to_array<std::pair<QStringView, Getter>>({
    { u"shell", &config::ConfigApps::shell },
    { u"terminal", &config::ConfigApps::terminal },
    { u"browser", &config::ConfigApps::browser },
    { u"editor", &config::ConfigApps::editor },
    { u"fileExplorer", &config::ConfigApps::fileExplorer },
    { u"audioSettings", &config::ConfigApps::audioSettings },
});

} // namespace

QStringList appNames() {
    QStringList names;
    for (const auto& entry : k_apps)
        names << entry.first.toString();
    return names;
}

QStringList appArgv(const QString& name) {
    const auto* entry = std::ranges::find(k_apps, name, &std::pair<QStringView, Getter>::first);
    return entry == k_apps.end() ? QStringList() : (config::Config::instance().apps().*entry->second)();
}

} // namespace caelestia::cli::common
