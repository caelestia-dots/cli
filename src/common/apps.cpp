#include "apps.hpp"

#include <qjsonarray.h>
#include <qstringview.h>

#include <caelestia/config/config.hpp>

#include <algorithm>
#include <array>
#include <utility>

namespace caelestia::cli::common {

using Qt::StringLiterals::operator""_s;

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

QHash<QString, QStringList> appArgvs(const QStringList& keys) {
    QHash<QString, QStringList> out;
    for (const auto& key : keys) {
        const auto argv = appArgv(key);
        if (!argv.isEmpty())
            out.insert(key, argv);
    }
    return out;
}

void writeApps(const QHash<QString, QStringList>& apps) {
    for (auto it = apps.cbegin(); it != apps.cend(); ++it)
        config::Config::instance().setValue(u"apps."_s + it.key(), QJsonArray::fromStringList(it.value()));
}

} // namespace caelestia::cli::common
