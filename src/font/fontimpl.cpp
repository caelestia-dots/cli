#include <qfile.h>
#include <qjsonarray.h>
#include <qjsondocument.h>
#include <qjsonobject.h>
#include <qtextstream.h>

#include "common/ansi.hpp"
#include "common/error.hpp"
#include "font.hpp"

namespace caelestia::cli::font {

using Qt::StringLiterals::operator""_s;
namespace ansi = common::ansi;

namespace {

constexpr QStringView k_noState = u"Font has not been set or is invalid";

struct LoadedState {
    bool exists = false;
    bool valid = true;
    QJsonObject root;
};

void printJson(const QJsonObject& json) {
    QTextStream(stdout) << QJsonDocument(json).toJson(QJsonDocument::Indented) << u'\n';
}

void printWarnings(const QStringList& warnings) {
    for (const auto& warning : warnings)
        QTextStream(stderr) << warning << u'\n';
}

LoadedState loadState() {
    QFile file(statePath());
    if (!file.exists())
        return {};
    if (!file.open(QIODevice::ReadOnly))
        return { .exists = true, .valid = false };
    QJsonParseError error;
    const auto document = QJsonDocument::fromJson(file.readAll(), &error);
    if (error.error != QJsonParseError::NoError || !document.isObject())
        return { .exists = true, .valid = false };
    return { .exists = true, .valid = true, .root = document.object() };
}

QString roleValue(const QJsonObject& root, const QString& key) {
    const auto value = root.value(key);
    return value.isString() ? value.toString() : QString();
}

QStringList stringListValue(const QJsonObject& root, const QString& key) {
    QStringList values;
    const auto array = root.value(key).toArray();
    for (const auto& value : array)
        if (value.isString())
            values << value.toString();
    return values;
}

bool validateValue(const QString& raw, const QString& label, QString& normalised, QString& error) {
    const auto trimmed = raw.trimmed();
    if (trimmed.isEmpty()) {
        error = u"%1 cannot be empty"_s.arg(label);
        return false;
    }
    for (const auto ch : trimmed) {
        const auto code = ch.unicode();
        if (code < 0x20 || code == 0x7f) {
            error = u"%1 contains invalid characters"_s.arg(label);
            return false;
        }
    }
    normalised = trimmed;
    return true;
}

bool saveState(const QJsonObject& state, QString& error) {
    return writeAtomic(statePath(), QJsonDocument(state).toJson(QJsonDocument::Indented), &error);
}

ApplyResult applyState(
    const QJsonObject& state, const QString& target, bool skipShell, bool dryRun, const CommandRunner& runner) {
    const ApplyOptions options{
        .ui = roleValue(state, u"ui"_s),
        .mono = roleValue(state, u"mono"_s),
        .target = target,
        .skipShell = skipShell,
        .dryRun = dryRun,
        .disabledTargets = stringListValue(state, u"disabledTargets"_s),
        .runner = runner,
    };
    return applyFonts(options);
}

QJsonObject stateOutput(const QJsonObject& state, const ApplyResult& result) {
    QJsonObject out;
    for (const auto& key : { u"ui"_s, u"mono"_s, u"uiStyle"_s, u"monoStyle"_s }) {
        if (state.value(key).isString())
            out.insert(key, state.value(key));
    }
    out.insert(u"applied"_s, QJsonArray::fromStringList(result.applied));
    if (!result.warnings.isEmpty())
        out.insert(u"warnings"_s, QJsonArray::fromStringList(result.warnings));
    return out;
}

int reportState(const QJsonObject& state, const QString& role, const QString& family, const ApplyResult& result,
    const parser::Context& context) {
    if (context.json) {
        printJson(stateOutput(state, result));
        return 0;
    }

    printWarnings(result.warnings);
    if (role == u"ui"_s)
        QTextStream(stdout) << u"UI font set to %1\n"_s.arg(family);
    else
        QTextStream(stdout) << u"Mono font set to %1\n"_s.arg(family);
    return 0;
}

} // namespace

QString statePath() {
    return fontsPath();
}

int get(const GetArgs& args, const parser::Context& context) {
    const auto loaded = loadState();
    if (!loaded.exists || !loaded.valid)
        return common::printError(k_noState.toString(), context.json);

    const auto ui = roleValue(loaded.root, u"ui"_s);
    const auto mono = roleValue(loaded.root, u"mono"_s);
    const bool all = !args.ui && !args.mono;
    const bool wantUi = all || args.ui;
    const bool wantMono = all || args.mono;

    if ((args.ui && ui.isEmpty()) || (args.mono && mono.isEmpty()) || (all && ui.isEmpty() && mono.isEmpty()))
        return common::printError(k_noState.toString(), context.json);

    if (context.json) {
        QJsonObject json;
        if (wantUi && !ui.isEmpty())
            json.insert(u"ui"_s, ui);
        if (wantMono && !mono.isEmpty())
            json.insert(u"mono"_s, mono);
        printJson(json);
        return 0;
    }

    const bool single = args.ui + args.mono == 1;
    const auto print = [single](const QString& label, const QString& value) {
        if (single)
            QTextStream(stdout) << value << u'\n';
        else
            QTextStream(stdout) << ansi::styled(ansi::Bold | ansi::Cyan, label + u':') << u' ' << value << u'\n';
    };

    if (wantUi && !ui.isEmpty())
        print(u"UI"_s, ui);
    if (wantMono && !mono.isEmpty())
        print(u"Mono"_s, mono);
    return 0;
}

int set(const SetArgs& args, const parser::Context& context, const CommandRunner& runner) {
    if (args.target && !isKnownTarget(*args.target))
        return common::printError(u"Unknown target \"%1\""_s.arg(*args.target), context.json);

    QString error;
    std::optional<QString> ui;
    std::optional<QString> mono;
    if (args.ui) {
        QString normalised;
        if (!validateValue(*args.ui, u"Font family"_s, normalised, error))
            return common::printError(error, context.json);
        ui = normalised;
    }
    if (args.mono) {
        QString normalised;
        if (!validateValue(*args.mono, u"Font family"_s, normalised, error))
            return common::printError(error, context.json);
        mono = normalised;
    }

    const auto loaded = loadState();
    if (!loaded.valid)
        return common::printError(k_noState.toString(), context.json);

    auto state = loaded.root;
    if (ui)
        state.insert(u"ui"_s, *ui);
    if (mono)
        state.insert(u"mono"_s, *mono);

    if (!args.dryRun && !saveState(state, error))
        return common::printError(u"Failed to save fonts: %1"_s.arg(error), context.json);

    ApplyResult result;
    if (!args.noApply)
        result = applyState(state, args.target.value_or(QString()), args.skipShell, args.dryRun, runner);

    if (context.json) {
        printJson(stateOutput(state, result));
        return 0;
    }

    printWarnings(result.warnings);
    if (ui)
        QTextStream(stdout) << u"UI font set to %1\n"_s.arg(*ui);
    if (mono)
        QTextStream(stdout) << u"Mono font set to %1\n"_s.arg(*mono);
    return 0;
}

int apply(const ApplyArgs& args, const parser::Context& context, const CommandRunner& runner) {
    if (args.target && !isKnownTarget(*args.target))
        return common::printError(u"Unknown target \"%1\""_s.arg(*args.target), context.json);

    const auto loaded = loadState();
    if (!loaded.exists) {
        if (context.json)
            printJson({ { u"applied"_s, QJsonArray() } });
        return 0;
    }
    if (!loaded.valid)
        return common::printError(k_noState.toString(), context.json);

    const auto ui = roleValue(loaded.root, u"ui"_s);
    const auto mono = roleValue(loaded.root, u"mono"_s);
    if (ui.isEmpty() && mono.isEmpty()) {
        if (context.json)
            printJson({ { u"applied"_s, QJsonArray() } });
        return 0;
    }

    const auto result = applyState(loaded.root, args.target.value_or(QString()), args.skipShell, args.dryRun, runner);
    if (context.json) {
        QJsonObject json{ { u"applied"_s, QJsonArray::fromStringList(result.applied) } };
        if (!result.warnings.isEmpty())
            json.insert(u"warnings"_s, QJsonArray::fromStringList(result.warnings));
        printJson(json);
        return 0;
    }

    printWarnings(result.warnings);
    if (!result.applied.isEmpty())
        QTextStream(stdout) << u"Applied fonts to %1\n"_s.arg(result.applied.join(u", "_s));
    return 0;
}

int hook(const HookArgs& args, const parser::Context& context, const CommandRunner& runner) {
    if (args.role != u"ui"_s && args.role != u"mono"_s)
        return common::printError(u"Invalid font role \"%1\""_s.arg(args.role), context.json);
    if (args.rest.isEmpty() || args.rest.size() > 2)
        return parser::usageError(context, u"expected <ROLE> <FAMILY> or <ROLE> <STYLE> <FAMILY>"_s);

    QString error;
    QString family;
    QString style;
    if (args.rest.size() == 2 && !validateValue(args.rest.at(0), u"Font style"_s, style, error))
        return common::printError(error, context.json);
    if (!validateValue(args.rest.last(), u"Font family"_s, family, error))
        return common::printError(error, context.json);

    const auto loaded = loadState();
    if (!loaded.valid)
        return common::printError(k_noState.toString(), context.json);

    auto state = loaded.root;
    const auto styleKey = args.role == u"ui"_s ? u"uiStyle"_s : u"monoStyle"_s;
    state.insert(args.role, family);
    if (!style.isEmpty())
        state.insert(styleKey, style);
    else
        state.remove(styleKey);

    if (!saveState(state, error))
        return common::printError(u"Failed to save fonts: %1"_s.arg(error), context.json);

    const auto result = applyState(state, QString(), true, false, runner);
    return reportState(state, args.role, family, result, context);
}

int targets(const parser::NoArgs& args, const parser::Context& context) {
    Q_UNUSED(args);
    const auto loaded = loadState();
    if (loaded.exists && !loaded.valid)
        return common::printError(k_noState.toString(), context.json);
    const auto disabled = loaded.valid ? stringListValue(loaded.root, u"disabledTargets"_s) : QStringList();
    const auto infos = targetInfos(disabled);

    if (context.json) {
        QJsonArray array;
        for (const auto& info : infos) {
            array << QJsonObject{
                { u"name"_s, info.name },
                { u"enabled"_s, info.enabled },
                { u"detected"_s, info.detected },
            };
        }
        printJson({ { u"targets"_s, array } });
        return 0;
    }

    const auto row = [](const QString& name, const QString& enabled, const QString& detected) {
        return name.leftJustified(12, u' ') + u' ' + enabled.leftJustified(8, u' ') + u' ' + detected;
    };
    QTextStream(stdout) << row(u"NAME"_s, u"ENABLED"_s, u"DETECTED"_s) << u'\n';
    for (const auto& info : infos)
        QTextStream(stdout) << row(info.name, info.enabled ? u"yes"_s : u"no"_s, info.detected ? u"yes"_s : u"no"_s)
                            << u'\n';
    return 0;
}

} // namespace caelestia::cli::font
