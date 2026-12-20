#include "tui/configuremodel.hpp"

#include <qstringbuilder.h>

#include <caelestia/dots/generator.hpp>

#include <algorithm>
#include <utility>

using Qt::StringLiterals::operator""_s;

namespace caelestia::cli::tui {

ConfigureModel::ConfigureModel(dots::Manifest manifest, dots::Config initial, QHash<QString, QStringList> newMembers,
    QHash<QString, QStringList> currentApps)
    : m_manifest(std::move(manifest))
    , m_config(std::move(initial))
    , m_newMembers(std::move(newMembers))
    , m_currentApps(std::move(currentApps)) {
    for (const auto& group : std::as_const(m_manifest.groups))
        refreshDefault(group);
}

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
        refreshDefault(*spec);
        return true;
    }

    if (single(*spec))
        picks.clear();
    else if (spec->max > 0 && picks.size() >= spec->max)
        return false;

    picks.insert(member);
    refreshDefault(*spec);
    return true;
}

QString ConfigureModel::defaultMember(const QString& group) const {
    const auto* spec = m_manifest.group(group);
    return spec != nullptr && execMembers(*spec).size() > 1 ? m_defaults.value(group) : QString();
}

bool ConfigureModel::setDefault(const QString& group, const QString& member) {
    const auto* spec = m_manifest.group(group);
    if (spec == nullptr)
        return false;
    const auto members = execMembers(*spec);
    const auto named = [&member](const dots::Component* candidate) {
        return candidate->name == member;
    };
    if (members.size() < 2 || std::ranges::none_of(members, named))
        return false;
    m_defaults[group] = member;
    m_chosen.insert(group);
    return true;
}

QHash<QString, QStringList> ConfigureModel::chosenApps() const {
    QHash<QString, QStringList> out;
    for (const auto& group : std::as_const(m_manifest.groups)) {
        if (const auto* member =
                m_chosen.contains(group.name) ? m_manifest.component(m_defaults.value(group.name)) : nullptr)
            out.insert(group.app, member->exec);
    }
    return out;
}

QStringList ConfigureModel::problems() const {
    return dots::Generator(m_manifest).validate(m_config).errors;
}

const dots::Config& ConfigureModel::config() const {
    return m_config;
}

QList<const dots::Component*> ConfigureModel::execMembers(const dots::Group& group) const {
    QList<const dots::Component*> out;
    if (group.app.isEmpty())
        return out;
    const auto& picks = m_config.groups.value(group.name);
    for (const auto& member : group.members) {
        if (!member.exec.isEmpty() && picks.contains(member.name))
            out << &member;
    }
    return out;
}

void ConfigureModel::refreshDefault(const dots::Group& group) {
    const auto members = execMembers(group);
    if (members.size() < 2)
        m_chosen.remove(group.name);
    if (members.isEmpty()) {
        m_defaults.remove(group.name);
        return;
    }
    const auto marked = m_defaults.value(group.name);
    if (std::ranges::any_of(members, [&marked](const dots::Component* member) {
            return member->name == marked;
        }))
        return;

    const auto* fallback = members.first();
    if (!m_defaults.contains(group.name)) {
        const auto set = m_currentApps.value(group.app);
        for (const auto* member : members) {
            if (member->exec == set) {
                fallback = member;
                break;
            }
        }
    }
    m_defaults[group.name] = fallback->name;
}

} // namespace caelestia::cli::tui
