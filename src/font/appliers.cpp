#include "appliers.hpp"

#include <qdir.h>
#include <qfile.h>
#include <qfileinfo.h>
#include <qjsonarray.h>
#include <qjsondocument.h>
#include <qjsonobject.h>
#include <qprocess.h>
#include <qregularexpression.h>
#include <qsavefile.h>
#include <qstandardpaths.h>

#include <algorithm>
#include <optional>
#include <utility>

namespace caelestia::cli::font {

using Qt::StringLiterals::operator""_s;

namespace {

constexpr int k_commandTimeoutMs = 5000;
constexpr int k_defaultGtkSize = 11;

const QStringList& allTargets() {
    static const QStringList k_targets = {
        u"fontconfig"_s,
        u"gtk"_s,
        u"qt"_s,
        u"foot"_s,
        u"fuzzel"_s,
        u"hypr"_s,
        u"shell"_s,
        u"discord"_s,
        u"zed"_s,
        u"vscode"_s,
        u"firefox"_s,
    };
    return k_targets;
}

const QStringList& discordClients() {
    static const QStringList k_clients = {
        u"Equicord"_s,
        u"Vencord"_s,
        u"BetterDiscord"_s,
        u"equibop"_s,
        u"vesktop"_s,
        u"legcord"_s,
    };
    return k_clients;
}

const QStringList& vscodeClients() {
    static const QStringList k_clients = {
        u"VSCodium"_s,
        u"VSCodium - Insiders"_s,
        u"Code"_s,
        u"Code - OSS"_s,
    };
    return k_clients;
}

bool isTargetEnabled(const QString& name, const QStringList& disabledTargets) {
    return !std::ranges::any_of(disabledTargets, [&name](const QString& disabled) {
        return disabled.compare(name, Qt::CaseInsensitive) == 0;
    });
}

void appendCommandWarning(const CommandResult& result, const QString& command, QStringList& warnings) {
    if (!result.succeeded && result.exitCode > 0)
        warnings << u"%1 failed with exit code %2"_s.arg(command).arg(result.exitCode);
}

std::optional<QString> readText(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return std::nullopt;
    return QString::fromUtf8(file.readAll());
}

bool writeText(const QString& path, const QString& text, QStringList& warnings) {
    QString error;
    if (!writeAtomic(path, text.toUtf8(), &error)) {
        warnings << u"Failed to write %1: %2"_s.arg(path, error);
        return false;
    }
    return true;
}

QString xmlEscape(QString value) {
    value.replace(u"&"_s, u"&amp;"_s);
    value.replace(u"<"_s, u"&lt;"_s);
    value.replace(u">"_s, u"&gt;"_s);
    value.replace(u"\""_s, u"&quot;"_s);
    value.replace(u"'"_s, u"&apos;"_s);
    return value;
}

QString cssEscape(QString value) {
    value.replace(u"\\"_s, u"\\\\"_s);
    value.replace(u"\""_s, u"\\\""_s);
    return value;
}

QString luaEscape(QString value) {
    value.replace(u"\\"_s, u"\\\\"_s);
    value.replace(u"\""_s, u"\\\""_s);
    return value;
}

QString jsonQuoted(const QString& value) {
    QJsonArray array;
    array.append(value);
    const auto text = QString::fromUtf8(QJsonDocument(array).toJson(QJsonDocument::Compact));
    auto escaped = text.mid(1, text.size() - 2);
    escaped.replace(QChar(0x2028), u"\\u2028"_s);
    escaped.replace(QChar(0x2029), u"\\u2029"_s);
    return escaped;
}

qsizetype skipQuoted(const QString& text, qsizetype start, QChar quote) {
    const qsizetype n = text.size();
    qsizetype i = start + 1;
    while (i < n) {
        if (text.at(i) == u'\\') {
            i += 2;
            continue;
        }
        if (text.at(i) == quote)
            return i + 1;
        ++i;
    }
    return n;
}

qsizetype skipLineComment(const QString& text, qsizetype start) {
    const qsizetype n = text.size();
    qsizetype i = start;
    while (i < n && text.at(i) != u'\n')
        ++i;
    return i;
}

qsizetype skipBlockComment(const QString& text, qsizetype start) {
    const qsizetype end = text.indexOf(u"*/"_s, start);
    return end < 0 ? text.size() : end + 2;
}

qsizetype skipJsonTrivia(const QString& text, qsizetype start) {
    const qsizetype n = text.size();
    qsizetype i = start;
    while (i < n) {
        const QChar c = text.at(i);
        if (c.isSpace()) {
            ++i;
            continue;
        }
        if (c == u'/' && i + 1 < n) {
            if (text.at(i + 1) == u'/') {
                i = skipLineComment(text, i + 2);
                continue;
            }
            if (text.at(i + 1) == u'*') {
                i = skipBlockComment(text, i + 2);
                continue;
            }
        }
        break;
    }
    return i;
}

QString decodeJsonString(const QString& raw) {
    if (raw.size() < 2 || !raw.startsWith(u'"') || !raw.endsWith(u'"'))
        return raw;
    QJsonParseError error;
    const auto document = QJsonDocument::fromJson((u"["_s + raw + u"]"_s).toUtf8(), &error);
    if (error.error != QJsonParseError::NoError)
        return raw.mid(1, raw.size() - 2);
    const auto array = document.array();
    return array.size() == 1 && array.at(0).isString() ? array.at(0).toString() : raw.mid(1, raw.size() - 2);
}

qsizetype scalarValueEnd(const QString& text, qsizetype start) {
    const qsizetype n = text.size();
    const QChar c = text.at(start);
    if (c == u'"')
        return skipQuoted(text, start, u'"');
    if (c == u'{' || c == u'[' || c == u'/')
        return start;
    qsizetype i = start;
    while (i < n) {
        const QChar ch = text.at(i);
        if (ch.isSpace() || ch == u',' || ch == u'}' || ch == u']')
            break;
        if (ch == u'/' && i + 1 < n && (text.at(i + 1) == u'/' || text.at(i + 1) == u'*'))
            break;
        ++i;
    }
    return i;
}

enum class JsoncMatch : quint8 {
    NotFound,
    Replaced,
    NonScalar,
};

JsoncMatch replaceJsoncValue(
    QString& text, qsizetype strStart, qsizetype strEnd, const QString& key, const QString& quoted) {
    const qsizetype n = text.size();
    const qsizetype after = skipJsonTrivia(text, strEnd);
    if (after >= n || text.at(after) != u':')
        return JsoncMatch::NotFound;
    if (decodeJsonString(text.mid(strStart, strEnd - strStart)) != key)
        return JsoncMatch::NotFound;
    const qsizetype valueStart = skipJsonTrivia(text, after + 1);
    if (valueStart >= n)
        return JsoncMatch::NonScalar;
    const qsizetype valueEnd = scalarValueEnd(text, valueStart);
    if (valueEnd <= valueStart)
        return JsoncMatch::NonScalar;
    text.replace(valueStart, valueEnd - valueStart, quoted);
    return JsoncMatch::Replaced;
}

struct JsoncState {
    qsizetype rootStart = -1;
    bool rootEmpty = false;
    int braceDepth = 0;
    int bracketDepth = 0;
};

void updateJsoncState(const QString& text, qsizetype pos, JsoncState& state) {
    const QChar c = text.at(pos);
    if (c == u'{') {
        if (state.rootStart >= 0 || state.braceDepth > 0 || state.bracketDepth > 0) {
            ++state.braceDepth;
            return;
        }
        state.rootStart = pos;
        state.braceDepth = 1;
        const qsizetype next = skipJsonTrivia(text, pos + 1);
        state.rootEmpty = next < text.size() && text.at(next) == u'}';
    } else if (c == u'}' && state.braceDepth > 0) {
        --state.braceDepth;
    } else if (c == u'[') {
        ++state.bracketDepth;
    } else if (c == u']' && state.bracketDepth > 0) {
        --state.bracketDepth;
    }
}

QString setJsoncKey(QString text, const QString& key, const QString& value) {
    const auto quoted = jsonQuoted(value);
    const qsizetype n = text.size();
    JsoncState state;

    qsizetype i = 0;
    while (i < n) {
        const QChar c = text.at(i);
        if (c == u'/' && i + 1 < n && text.at(i + 1) == u'/') {
            i = skipLineComment(text, i + 2);
            continue;
        }
        if (c == u'/' && i + 1 < n && text.at(i + 1) == u'*') {
            i = skipBlockComment(text, i + 2);
            continue;
        }
        if (c == u'"') {
            const qsizetype strStart = i;
            const qsizetype strEnd = skipQuoted(text, i, u'"');
            if (state.rootStart >= 0 && state.braceDepth == 1 && state.bracketDepth == 0) {
                const auto matched = replaceJsoncValue(text, strStart, strEnd, key, quoted);
                if (matched != JsoncMatch::NotFound)
                    return text;
            }
            i = strEnd;
            continue;
        }
        if (c == u'{' || c == u'}' || c == u'[' || c == u']') {
            updateJsoncState(text, i, state);
            ++i;
            continue;
        }
        ++i;
    }

    if (state.rootStart < 0)
        return u"{\n  \"%1\": %2\n}\n"_s.arg(key, quoted);

    const auto entry = state.rootEmpty ? u"\"%1\": %2"_s.arg(key, quoted) : u"\"%1\": %2,"_s.arg(key, quoted);
    text.insert(state.rootStart + 1, u'\n' + u"  "_s + entry);
    return text;
}

bool replaceCssDeclaration(QString& text, qsizetype pos, const QString& variable, const QString& escaped) {
    const qsizetype n = text.size();
    if (pos > 0) {
        const QChar prev = text.at(pos - 1);
        if (prev.isLetterOrNumber() || prev == u'-' || prev == u'_')
            return false;
    }
    if (text.mid(pos, variable.size()) != variable)
        return false;
    qsizetype j = pos + variable.size();
    if (j >= n || text.at(j) != u':')
        return false;
    ++j;
    while (j < n && text.at(j).isSpace())
        ++j;
    if (j >= n || text.at(j) != u'"')
        return false;
    const qsizetype valueStart = j;
    const qsizetype valueEnd = skipQuoted(text, j, u'"');
    text.replace(valueStart, valueEnd - valueStart, u'"' + escaped + u'"');
    return true;
}

QString replaceCssValue(QString text, const QString& variable, const QString& escaped) {
    const qsizetype n = text.size();
    qsizetype i = 0;
    while (i < n) {
        const QChar c = text.at(i);
        if (c == u'/' && i + 1 < n && text.at(i + 1) == u'*') {
            i = skipBlockComment(text, i + 2);
            continue;
        }
        if (c == u'"' || c == u'\'') {
            i = skipQuoted(text, i, c);
            continue;
        }
        if (replaceCssDeclaration(text, i, variable, escaped))
            return text;
        ++i;
    }
    return text;
}

struct IniDocument {
    QStringList lines;
    QString eol = u"\n"_s;
};

IniDocument splitIni(const QString& text) {
    IniDocument doc;
    if (text.isEmpty())
        return doc;
    if (text.contains(u"\r\n"_s))
        doc.eol = u"\r\n"_s;
    doc.lines = text.split(u'\n');
    for (auto& line : doc.lines)
        if (line.endsWith(u'\r'))
            line.chop(1);
    if (!doc.lines.isEmpty() && doc.lines.last().isEmpty())
        doc.lines.removeLast();
    return doc;
}

QString joinIni(const IniDocument& doc) {
    return doc.lines.join(doc.eol) + doc.eol;
}

QString stripIniComment(const QString& line) {
    for (qsizetype i = 0; i < line.size(); ++i) {
        if (line.at(i) == u'#' || line.at(i) == u';')
            return line.left(i);
    }
    return line;
}

QString iniSectionName(const QString& line) {
    const auto stripped = stripIniComment(line).trimmed();
    if (!stripped.startsWith(u'[') || !stripped.endsWith(u']'))
        return {};
    return stripped.mid(1, stripped.size() - 2).trimmed();
}

bool isIniHeader(const QString& line) {
    const auto stripped = stripIniComment(line).trimmed();
    return stripped.startsWith(u'[') && stripped.endsWith(u']');
}

QString updateIniValue(const QString& text, const QString& section, const QString& key, const QString& value) {
    auto doc = splitIni(text);
    auto& lines = doc.lines;

    const auto header = u'[' + section + u']';
    qsizetype start = -1;
    for (qsizetype i = 0; i < lines.size(); ++i) {
        if (iniSectionName(lines.at(i)) == section) {
            start = i;
            break;
        }
    }

    const auto keyPattern = QRegularExpression(u"^\\s*"_s + QRegularExpression::escape(key) + u"\\s*="_s);
    if (start < 0) {
        if (!lines.isEmpty() && !lines.last().trimmed().isEmpty())
            lines << QString();
        lines << header << key + u'=' + value;
    } else {
        qsizetype end = lines.size();
        for (qsizetype i = start + 1; i < lines.size(); ++i) {
            if (isIniHeader(lines.at(i))) {
                end = i;
                break;
            }
        }

        bool replaced = false;
        for (qsizetype i = start + 1; i < end; ++i) {
            if (keyPattern.match(lines.at(i)).hasMatch()) {
                lines[i] = key + u'=' + value;
                replaced = true;
                break;
            }
        }
        if (!replaced)
            lines.insert(end, key + u'=' + value);
    }

    return joinIni(doc);
}

QString fontconfigEscape(const QString& family) {
    QString escaped;
    escaped.reserve(family.size());
    for (const auto ch : family) {
        if (ch == u'\\' || ch == u':')
            escaped += u'\\';
        escaped += ch;
    }
    return escaped;
}

qsizetype optionColon(const QString& value) {
    for (qsizetype i = 0; i < value.size(); ++i) {
        if (value.at(i) == u'\\') {
            ++i;
            continue;
        }
        if (value.at(i) == u':')
            return i;
    }
    return -1;
}

QString updateIniFont(const QString& text, const QString& family, const QString& defaultSuffix) {
    auto doc = splitIni(text);
    auto& lines = doc.lines;
    const auto escapedFamily = fontconfigEscape(family);

    qsizetype mainStart = -1;
    for (qsizetype i = 0; i < lines.size(); ++i) {
        if (iniSectionName(lines.at(i)).compare(u"main"_s, Qt::CaseInsensitive) == 0) {
            mainStart = i;
            break;
        }
    }

    const auto keyPattern = QRegularExpression(uR"(^\s*font\s*=)"_s);
    bool inRoot = true;
    QString section;
    for (auto& line : lines) {
        if (isIniHeader(line)) {
            inRoot = false;
            section = iniSectionName(line);
            continue;
        }
        const bool inMain = section.compare(u"main"_s, Qt::CaseInsensitive) == 0;
        if ((!inRoot && !inMain) || !keyPattern.match(line).hasMatch())
            continue;
        const auto eq = line.indexOf(u'=');
        const auto value = line.mid(eq + 1).trimmed();
        const auto colon = optionColon(value);
        const auto suffix = colon < 0 ? QString() : value.mid(colon);
        line = u"font="_s + escapedFamily + suffix;
        return joinIni(doc);
    }

    const auto entry = u"font="_s + escapedFamily + defaultSuffix;
    if (mainStart >= 0) {
        qsizetype mainEnd = lines.size();
        for (qsizetype i = mainStart + 1; i < lines.size(); ++i) {
            if (isIniHeader(lines.at(i))) {
                mainEnd = i;
                break;
            }
        }
        lines.insert(mainEnd, entry);
    } else {
        lines.prepend(entry);
    }
    return joinIni(doc);
}

QString firefoxBlock(const QString& ui, const QString& mono) {
    QStringList lines;
    lines << u"// caelestia-font start (managed by caelestia-font)"_s;
    if (!ui.isEmpty()) {
        const auto uiJs = jsonQuoted(ui);
        lines << u"user_pref(\"font.name.sans-serif.x-western\", %1);"_s.arg(uiJs);
        lines << u"user_pref(\"font.name.sans-serif.x-unicode\", %1);"_s.arg(uiJs);
        lines << u"user_pref(\"font.default.x-western\", \"sans-serif\");"_s;
    }
    if (!mono.isEmpty()) {
        const auto monoJs = jsonQuoted(mono);
        lines << u"user_pref(\"font.name.monospace.x-western\", %1);"_s.arg(monoJs);
        lines << u"user_pref(\"font.name.monospace.x-unicode\", %1);"_s.arg(monoJs);
    }
    lines << u"// caelestia-font end"_s;
    return lines.join(u'\n') + u'\n';
}

QString canonicalPath(const QString& path) {
    const auto canonical = QFileInfo(path).canonicalFilePath();
    return canonical.isEmpty() ? QFileInfo(path).absoluteFilePath() : canonical;
}

QString profileCandidate(const QString& base, const QString& path, bool isRelative) {
    if (isRelative)
        return QDir(base).filePath(path);
    if (path.startsWith(u"~/"_s))
        return QDir(homeDir()).filePath(path.mid(2));
    return path;
}

QStringList profilesFromIni(const QString& base) {
    QStringList profiles;
    const auto ini = readText(QDir(base).filePath(u"profiles.ini"_s));
    if (!ini)
        return profiles;

    QString section;
    QString path;
    bool isRelative = true;
    bool hasPath = false;
    const auto flush = [&] {
        if (hasPath && section.startsWith(u"[Profile"_s)) {
            const auto candidate = profileCandidate(base, path, isRelative);
            if (QFileInfo(candidate).isDir())
                profiles << candidate;
        }
        path.clear();
        hasPath = false;
        isRelative = true;
    };

    for (const auto& raw : ini->split(u'\n')) {
        const auto line = raw.trimmed();
        if (line.startsWith(u'[') && line.endsWith(u']')) {
            flush();
            section = line;
            continue;
        }
        if (!section.startsWith(u"[Profile"_s) || !line.contains(u'='))
            continue;
        const auto eq = line.indexOf(u'=');
        const auto key = line.left(eq).trimmed();
        const auto value = line.mid(eq + 1).trimmed();
        if (key == u"Path"_s) {
            path = value;
            hasPath = true;
        } else if (key == u"IsRelative"_s) {
            isRelative = value != u"0";
        }
    }
    flush();
    return profiles;
}

QStringList profilesFromBase(const QString& base) {
    if (!QDir(base).exists())
        return {};

    auto profiles = profilesFromIni(base);
    const auto entries = QDir(base).entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot);
    for (const auto& entry : entries)
        if (QFileInfo::exists(entry.absoluteFilePath() + u"/prefs.js"_s))
            profiles << entry.absoluteFilePath();
    return profiles;
}

QStringList firefoxProfiles() {
    QStringList profiles;
    const QStringList bases = {
        configPath(u"mozilla/firefox"_s),
        configPath(u"zen"_s),
        QDir(homeDir()).filePath(u".mozilla/firefox"_s),
        QDir(homeDir()).filePath(u".zen"_s),
    };

    QStringList seen;
    for (const auto& base : bases) {
        for (const auto& profile : profilesFromBase(base)) {
            const auto resolved = canonicalPath(profile);
            if (seen.contains(resolved))
                continue;
            seen << resolved;
            profiles << profile;
        }
    }
    return profiles;
}

bool detectTarget(const QString& name) {
    if (name == u"fontconfig"_s)
        return QFileInfo::exists(configPath(u"fontconfig"_s)) || QFileInfo::exists(u"/etc/fonts/fonts.conf"_s);
    if (name == u"gtk"_s)
        return QDir(configPath(u"gtk-3.0"_s)).exists() || QDir(configPath(u"gtk-4.0"_s)).exists() ||
               !QStandardPaths::findExecutable(u"gsettings"_s).isEmpty();
    if (name == u"qt"_s)
        return QFileInfo::exists(configPath(u"qtengine/config.json"_s));
    if (name == u"foot"_s)
        return QFileInfo::exists(configPath(u"foot/foot.ini"_s));
    if (name == u"fuzzel"_s)
        return QFileInfo::exists(configPath(u"fuzzel/fuzzel.ini"_s));
    if (name == u"hypr"_s)
        return QFileInfo::exists(configPath(u"hypr/hyprland/group.lua"_s));
    if (name == u"shell"_s)
        return QFileInfo::exists(configPath(u"caelestia/shell.json"_s));
    if (name == u"discord"_s) {
        return std::ranges::any_of(discordClients(), [](const QString& client) {
            return QFileInfo::exists(configPath(client + u"/themes/caelestia.theme.css"_s));
        });
    }
    if (name == u"zed"_s)
        return QFileInfo::exists(configPath(u"zed/settings.json"_s));
    if (name == u"vscode"_s) {
        return std::ranges::any_of(vscodeClients(), [](const QString& client) {
            return QFileInfo::exists(configPath(client + u"/User/settings.json"_s));
        });
    }
    if (name == u"firefox"_s)
        return !firefoxProfiles().isEmpty();
    return false;
}

int parseGtkSize(const QString& raw) {
    auto value = raw.trimmed();
    if (value.size() >= 2 &&
        ((value.startsWith(u'\'') && value.endsWith(u'\'')) || (value.startsWith(u'"') && value.endsWith(u'"')))) {
        value = value.mid(1, value.size() - 2).trimmed();
    }

    static const QRegularExpression k_pattern(uR"(\s+(\d+(?:\.\d+)?)$)"_s);
    const auto match = k_pattern.match(value);
    if (!match.hasMatch())
        return k_defaultGtkSize;

    bool ok = false;
    const auto size = match.captured(1).toDouble(&ok);
    if (!ok || size <= 0)
        return k_defaultGtkSize;
    return qRound(size);
}

bool applyFontconfig(const ApplyOptions& options, const CommandRunner& runner, QStringList& warnings) {
    if (options.ui.isEmpty() && options.mono.isEmpty())
        return false;
    if (options.dryRun)
        return true;

    const auto alias = [](const QStringList& names, const QString& target) {
        QString blocks;
        const auto escaped = xmlEscape(target);
        for (const auto& name : names) {
            blocks += u"  <alias binding=\"strong\">\n"_s + u"    <family>"_s + name + u"</family>\n"_s +
                      u"    <prefer>\n"_s + u"      <family>"_s + escaped + u"</family>\n"_s + u"    </prefer>\n"_s +
                      u"  </alias>\n"_s;
        }
        return blocks;
    };

    QString content = u"<?xml version=\"1.0\"?>\n"_s +
                      u"<!DOCTYPE fontconfig SYSTEM \"urn:fontconfig:fonts.dtd\">\n"_s +
                      u"<!-- Managed by caelestia-font -->\n"_s + u"<fontconfig>\n"_s;
    if (!options.ui.isEmpty())
        content += alias({ u"sans-serif"_s, u"system-ui"_s, u"ui-sans-serif"_s, u"Sans Serif"_s }, options.ui);
    if (!options.mono.isEmpty())
        content += alias({ u"monospace"_s, u"ui-monospace"_s, u"Monospace"_s }, options.mono);
    content += u"</fontconfig>\n"_s;

    if (!writeText(configPath(u"fontconfig/fonts.conf"_s), content, warnings))
        return false;
    const auto cache = runner(u"fc-cache"_s, { u"-f"_s });
    appendCommandWarning(cache, u"fc-cache"_s, warnings);
    return true;
}

bool applyGtk(const ApplyOptions& options, const CommandRunner& runner, QStringList& warnings) {
    if (options.ui.isEmpty() && options.mono.isEmpty())
        return false;
    if (options.dryRun)
        return true;

    const auto schema = u"org.gnome.desktop.interface"_s;
    int uiSize = k_defaultGtkSize;
    int monoSize = k_defaultGtkSize;
    if (!options.ui.isEmpty()) {
        const auto uiGet = runner(u"gsettings"_s, { u"get"_s, schema, u"font-name"_s });
        if (uiGet.succeeded)
            uiSize = parseGtkSize(uiGet.stdOut);
    }
    if (!options.mono.isEmpty()) {
        const auto monoGet = runner(u"gsettings"_s, { u"get"_s, schema, u"monospace-font-name"_s });
        if (monoGet.succeeded)
            monoSize = parseGtkSize(monoGet.stdOut);
    }

    if (!options.ui.isEmpty()) {
        const auto value = options.ui + u' ' + QString::number(uiSize);
        const auto setResult = runner(u"gsettings"_s, { u"set"_s, schema, u"font-name"_s, value });
        appendCommandWarning(setResult, u"gsettings set"_s, warnings);
        for (const auto& version : { u"gtk-3.0"_s, u"gtk-4.0"_s }) {
            const auto dir = configPath(version);
            if (!QDir(dir).exists())
                continue;
            const auto path = QDir(dir).filePath(u"settings.ini"_s);
            const auto existing = readText(path).value_or(QString());
            writeText(path, updateIniValue(existing, u"Settings"_s, u"gtk-font-name"_s, value), warnings);
        }
    }
    if (!options.mono.isEmpty()) {
        const auto value = options.mono + u' ' + QString::number(monoSize);
        const auto setResult = runner(u"gsettings"_s, { u"set"_s, schema, u"monospace-font-name"_s, value });
        appendCommandWarning(setResult, u"gsettings set"_s, warnings);
    }
    return true;
}

bool applyQt(const ApplyOptions& options, const CommandRunner& runner, QStringList& warnings) {
    Q_UNUSED(runner);
    const auto path = configPath(u"qtengine/config.json"_s);
    if (!QFileInfo::exists(path) || (options.ui.isEmpty() && options.mono.isEmpty()))
        return false;
    if (options.dryRun)
        return true;

    const auto text = readText(path);
    if (!text)
        return false;

    QJsonParseError error;
    const auto document = QJsonDocument::fromJson(text->toUtf8(), &error);
    if (error.error != QJsonParseError::NoError || !document.isObject()) {
        warnings << u"Failed to parse %1"_s.arg(path);
        return false;
    }

    auto root = document.object();
    auto theme = root.value(u"theme"_s).toObject();
    const auto update = [&theme](const QString& key, const QString& family) {
        if (family.isEmpty())
            return;
        auto node = theme.value(key).toObject();
        node.insert(u"family"_s, family);
        theme.insert(key, node);
    };
    update(u"font"_s, options.ui);
    update(u"fontFixed"_s, options.mono);
    root.insert(u"theme"_s, theme);
    return writeText(path, QString::fromUtf8(QJsonDocument(root).toJson(QJsonDocument::Indented)), warnings);
}

bool applyIniTarget(const ApplyOptions& options, const QString& path, const QString& family,
    const QString& defaultSuffix, const CommandRunner& runner, QStringList& warnings) {
    Q_UNUSED(runner);
    if (family.isEmpty() || !QFileInfo::exists(path))
        return false;
    if (options.dryRun)
        return true;
    const auto existing = readText(path);
    if (!existing)
        return false;
    return writeText(path, updateIniFont(*existing, family, defaultSuffix), warnings);
}

bool applyFoot(const ApplyOptions& options, const CommandRunner& runner, QStringList& warnings) {
    return applyIniTarget(options, configPath(u"foot/foot.ini"_s), options.mono, u":size=12"_s, runner, warnings);
}

bool applyFuzzel(const ApplyOptions& options, const CommandRunner& runner, QStringList& warnings) {
    return applyIniTarget(options, configPath(u"fuzzel/fuzzel.ini"_s), options.ui, QString(), runner, warnings);
}

bool applyHypr(const ApplyOptions& options, const CommandRunner& runner, QStringList& warnings) {
    const auto path = configPath(u"hypr/hyprland/group.lua"_s);
    if (options.ui.isEmpty() || !QFileInfo::exists(path))
        return false;
    if (options.dryRun)
        return true;

    if (const auto text = readText(path)) {
        auto lines = text->split(u'\n');
        const auto pattern = QRegularExpression(uR"re((font_family\s*=\s*)"(?:\\.|[^"\\])*")re"_s);
        bool changed = false;
        for (auto& line : lines) {
            if (line.trimmed().startsWith(u"--"_s))
                continue;
            const auto match = pattern.match(line);
            if (!match.hasMatch())
                continue;
            const auto replacement = match.captured(1) + u'"' + luaEscape(options.ui) + u'"';
            line.replace(match.capturedStart(0), match.capturedLength(0), replacement);
            changed = true;
            break;
        }
        if (changed)
            writeText(path, lines.join(u'\n'), warnings);
    }
    const auto reload = runner(u"hyprctl"_s, { u"reload"_s });
    appendCommandWarning(reload, u"hyprctl reload"_s, warnings);
    return true;
}

bool applyShell(const ApplyOptions& options, const CommandRunner& runner, QStringList& warnings) {
    Q_UNUSED(runner);
    if (options.skipShell || (options.ui.isEmpty() && options.mono.isEmpty()))
        return false;

    const auto path = configPath(u"caelestia/shell.json"_s);
    const bool exists = QFileInfo::exists(path);
    if (!exists && options.target != u"shell"_s)
        return false;
    if (options.dryRun)
        return true;

    QJsonObject root;
    if (exists) {
        const auto text = readText(path);
        if (!text)
            return false;
        QJsonParseError error;
        const auto document = QJsonDocument::fromJson(text->toUtf8(), &error);
        if (error.error != QJsonParseError::NoError || !document.isObject()) {
            warnings << u"Failed to parse %1"_s.arg(path);
            return false;
        }
        root = document.object();
    }

    auto appearance = root.value(u"appearance"_s).toObject();
    auto font = appearance.value(u"font"_s).toObject();
    if (!options.ui.isEmpty()) {
        for (const auto& role : { u"headline"_s, u"title"_s, u"body"_s, u"label"_s }) {
            auto node = font.value(role).toObject();
            node.insert(u"family"_s, options.ui);
            font.insert(role, node);
        }
        font.insert(u"clock"_s, options.ui);
        font.insert(u"workspaces"_s, options.ui);
    }
    if (!options.mono.isEmpty()) {
        auto node = font.value(u"mono"_s).toObject();
        node.insert(u"family"_s, options.mono);
        font.insert(u"mono"_s, node);
    }
    appearance.insert(u"font"_s, font);
    root.insert(u"appearance"_s, appearance);
    return writeText(path, QString::fromUtf8(QJsonDocument(root).toJson(QJsonDocument::Indented)), warnings);
}

bool applyDiscord(const ApplyOptions& options, const CommandRunner& runner, QStringList& warnings) {
    Q_UNUSED(runner);
    if (options.ui.isEmpty() && options.mono.isEmpty())
        return false;

    bool any = false;
    for (const auto& client : discordClients()) {
        const auto path = configPath(client + u"/themes/caelestia.theme.css"_s);
        if (!QFileInfo::exists(path))
            continue;
        any = true;
        if (options.dryRun)
            continue;
        const auto existing = readText(path);
        if (!existing)
            continue;
        auto text = *existing;
        if (!options.ui.isEmpty())
            text = replaceCssValue(text, u"--font"_s, cssEscape(options.ui));
        if (!options.mono.isEmpty())
            text = replaceCssValue(text, u"--code-font"_s, cssEscape(options.mono));
        if (text != *existing)
            writeText(path, text, warnings);
    }
    return any;
}

bool applyZed(const ApplyOptions& options, const CommandRunner& runner, QStringList& warnings) {
    Q_UNUSED(runner);
    const auto path = configPath(u"zed/settings.json"_s);
    if ((options.ui.isEmpty() && options.mono.isEmpty()) || !QFileInfo::exists(path))
        return false;
    if (options.dryRun)
        return true;
    const auto existing = readText(path);
    if (!existing)
        return false;
    auto text = *existing;
    if (!options.ui.isEmpty())
        text = setJsoncKey(text, u"ui_font_family"_s, options.ui);
    if (!options.mono.isEmpty())
        text = setJsoncKey(text, u"buffer_font_family"_s, options.mono);
    if (text == *existing)
        return true;
    return writeText(path, text, warnings);
}

bool applyVscode(const ApplyOptions& options, const CommandRunner& runner, QStringList& warnings) {
    Q_UNUSED(runner);
    if (options.mono.isEmpty())
        return false;

    bool any = false;
    for (const auto& client : vscodeClients()) {
        const auto path = configPath(client + u"/User/settings.json"_s);
        if (!QFileInfo::exists(path))
            continue;
        any = true;
        if (options.dryRun)
            continue;
        const auto existing = readText(path);
        if (!existing)
            continue;
        auto text = *existing;
        text = setJsoncKey(text, u"editor.fontFamily"_s, options.mono);
        text = setJsoncKey(text, u"terminal.integrated.fontFamily"_s, options.mono);
        if (text != *existing)
            writeText(path, text, warnings);
    }
    return any;
}

bool applyFirefox(const ApplyOptions& options, const CommandRunner& runner, QStringList& warnings) {
    Q_UNUSED(runner);
    if (options.ui.isEmpty() && options.mono.isEmpty())
        return false;
    const auto profiles = firefoxProfiles();
    if (profiles.isEmpty())
        return false;
    if (options.dryRun)
        return true;

    const auto block = firefoxBlock(options.ui, options.mono);
    const QRegularExpression managedBlock(
        uR"(// caelestia-font start \(managed by caelestia-font\)\r?\n.*?// caelestia-font end(?:\r?\n)?)"_s,
        QRegularExpression::DotMatchesEverythingOption);

    for (const auto& profile : profiles) {
        const auto path = QDir(profile).filePath(u"user.js"_s);
        auto cleaned = readText(path).value_or(QString());
        cleaned.remove(managedBlock);
        if (!cleaned.isEmpty() && !cleaned.endsWith(u'\n'))
            cleaned += u'\n';
        writeText(path, cleaned + block, warnings);
    }
    return true;
}

} // namespace

CommandRunner defaultCommandRunner() {
    return [](const QString& program, const QStringList& args) {
        CommandResult result;
        QProcess process;
        process.start(program, args);
        if (!process.waitForStarted(k_commandTimeoutMs)) {
            result.stdErr = process.errorString();
            return result;
        }
        if (!process.waitForFinished(k_commandTimeoutMs)) {
            process.kill();
            process.waitForFinished(1000);
            result.stdErr = u"Timed out"_s;
            return result;
        }
        result.exitCode = process.exitCode();
        result.succeeded = process.exitStatus() == QProcess::NormalExit && result.exitCode == 0;
        result.stdOut = QString::fromUtf8(process.readAllStandardOutput());
        result.stdErr = QString::fromUtf8(process.readAllStandardError());
        return result;
    };
}

QString homeDir() {
    const auto home = qEnvironmentVariable("HOME");
    return home.isEmpty() ? QDir::homePath() : home;
}

QString configDir() {
    const auto xdg = qEnvironmentVariable("XDG_CONFIG_HOME");
    return xdg.isEmpty() ? QDir(homeDir()).filePath(u".config"_s) : QDir::cleanPath(xdg);
}

QString configPath(const QString& relative) {
    return QDir(configDir()).filePath(relative);
}

QString fontsPath() {
    return configPath(u"caelestia/fonts.json"_s);
}

bool writeAtomic(const QString& path, const QByteArray& data, QString* error) {
    QString targetPath = path;
    QFileInfo info(path);
    if (info.isSymLink()) {
        const auto canonical = info.canonicalFilePath();
        if (!canonical.isEmpty()) {
            targetPath = canonical;
            info = QFileInfo(targetPath);
        }
    }
    if (!QDir().mkpath(info.absolutePath())) {
        if (error)
            *error = u"failed to create directory"_s;
        return false;
    }

    QSaveFile file(targetPath);
    if (!file.open(QIODevice::WriteOnly)) {
        if (error)
            *error = file.errorString();
        return false;
    }
    if (info.exists() && !file.setPermissions(info.permissions())) {
        if (error)
            *error = u"failed to preserve permissions"_s;
        file.cancelWriting();
        return false;
    }
    if (file.write(data) != data.size()) {
        if (error)
            *error = file.errorString();
        file.cancelWriting();
        return false;
    }
    if (!file.commit()) {
        if (error)
            *error = file.errorString();
        return false;
    }
    return true;
}

QStringList targetNames() {
    return allTargets();
}

bool isKnownTarget(const QString& name) {
    return allTargets().contains(name);
}

QList<TargetInfo> targetInfos(const QStringList& disabledTargets) {
    QList<TargetInfo> infos;
    for (const auto& name : allTargets())
        infos << TargetInfo{
            .name = name,
            .enabled = isTargetEnabled(name, disabledTargets),
            .detected = detectTarget(name),
        };
    return infos;
}

ApplyResult applyFonts(const ApplyOptions& options) {
    ApplyResult result;
    const auto runner = options.runner ? options.runner : defaultCommandRunner();
    const auto targets = options.target.isEmpty() ? allTargets() : QStringList{ options.target };

    for (const auto& name : targets) {
        if (!isTargetEnabled(name, options.disabledTargets)) {
            if (!options.target.isEmpty())
                result.warnings << u"Target \"%1\" is disabled in fonts.json"_s.arg(name);
            continue;
        }

        bool applied = false;
        if (name == u"fontconfig"_s)
            applied = applyFontconfig(options, runner, result.warnings);
        else if (name == u"gtk"_s)
            applied = applyGtk(options, runner, result.warnings);
        else if (name == u"qt"_s)
            applied = applyQt(options, runner, result.warnings);
        else if (name == u"foot"_s)
            applied = applyFoot(options, runner, result.warnings);
        else if (name == u"fuzzel"_s)
            applied = applyFuzzel(options, runner, result.warnings);
        else if (name == u"hypr"_s)
            applied = applyHypr(options, runner, result.warnings);
        else if (name == u"shell"_s)
            applied = applyShell(options, runner, result.warnings);
        else if (name == u"discord"_s)
            applied = applyDiscord(options, runner, result.warnings);
        else if (name == u"zed"_s)
            applied = applyZed(options, runner, result.warnings);
        else if (name == u"vscode"_s)
            applied = applyVscode(options, runner, result.warnings);
        else if (name == u"firefox"_s)
            applied = applyFirefox(options, runner, result.warnings);

        if (applied)
            result.applied << name;
    }
    return result;
}

} // namespace caelestia::cli::font
