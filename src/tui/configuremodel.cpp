#include "tui/configuremodel.hpp"

#include <qstringbuilder.h>

#include <algorithm>
#include <utility>

#include "caelestia/dots/generator.hpp"

using Qt::StringLiterals::operator""_s;

namespace caelestia::cli::tui {

ConfigureModel::ConfigureModel(dots::Manifest manifest, dots::Config initial, QHash<QString, QStringList> newMembers)
    : m_manifest(std::move(manifest))
    , m_config(std::move(initial))
    , m_newMembers(std::move(newMembers)) {}

const QList<dots::Group>& ConfigureModel::groups() const {
    return m_manifest.groups;
}

bool ConfigureModel::single(const dots::Group& group) {
    return group.max == 1;
}

QString ConfigureModel::limits(const dots::Group& group) {
    if (group.min == 0 && group.max == 0)
        return {};
    if (group.min == group.max)
        return u"Pick exactly %1"_s.arg(group.min);
    if (group.max == 0)
        return u"Pick at least %1"_s.arg(group.min);
    if (group.min == 0)
        return u"Pick up to %1"_s.arg(group.max);
    return u"Pick %1 to %2"_s.arg(group.min).arg(group.max);
}

bool ConfigureModel::picked(const QString& group, const QString& member) const {
    return m_config.groups.value(group).contains(member);
}

bool ConfigureModel::isNew(const QString& group, const QString& member) const {
    return m_newMembers.value(group).contains(member);
}

bool ConfigureModel::toggle(const QString& group, const QString& member) {
    const auto* spec = m_manifest.group(group);
    if (spec == nullptr || std::ranges::find(spec->members, member, &dots::Component::name) == spec->members.end())
        return false;

    auto& picks = m_config.groups[group];
    if (picks.contains(member)) {
        if (single(*spec) && picks.size() <= spec->min)
            return false;
        picks.remove(member);
        return true;
    }

    if (single(*spec))
        picks.clear();
    else if (spec->max > 0 && picks.size() >= spec->max)
        return false;

    picks.insert(member);
    return true;
}

QString ConfigureModel::summary(const QString& group) const {
    const auto* spec = m_manifest.group(group);
    if (spec == nullptr)
        return {};

    QStringList names;
    for (const auto& member : spec->members) {
        if (picked(group, member.name))
            names << member.name;
    }
    return names.isEmpty() ? u"none"_s : names.join(u", ");
}

QStringList ConfigureModel::problems() const {
    return dots::Generator(m_manifest).validate(m_config).errors;
}

const dots::Config& ConfigureModel::config() const {
    return m_config;
}

} // namespace caelestia::cli::tui
