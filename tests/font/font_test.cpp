#include <qdir.h>
#include <qfile.h>
#include <qfileinfo.h>
#include <qjsonarray.h>
#include <qjsondocument.h>
#include <qjsonobject.h>
#include <qregularexpression.h>

#include <caelestia/config/config.hpp>

#include "font/font.hpp"
#include "common.hpp"

using namespace caelestia::cli::test;
namespace font = caelestia::cli::font;
namespace parser = caelestia::cli::parser;
namespace config = caelestia::config;

namespace {

QString callText(const QString& program, const QStringList& args) {
    return args.isEmpty() ? program : program + u' ' + args.join(u' ');
}

struct FakeRunner {
    QStringList calls;
    QString gtkUi = u"'Cantarell 13'"_s;
    QString gtkMono = u"'Source Code Pro 10'"_s;
    bool gtkGetFails = false;
    bool gsettingsSetFails = false;
    bool fcCacheFails = false;
    bool hyprFails = false;
    int hyprExitCode = -1;

    font::CommandRunner runner() {
        return [this](const QString& program, const QStringList& args) {
            calls << callText(program, args);
            font::CommandResult result;
            if (program == u"gsettings"_s && args.value(0) == u"get"_s) {
                if (gtkGetFails)
                    return result;
                result.succeeded = true;
                result.exitCode = 0;
                result.stdOut = args.value(2) == u"font-name"_s ? gtkUi : gtkMono;
                return result;
            }
            if (program == u"gsettings"_s && gsettingsSetFails) {
                result.exitCode = 1;
                return result;
            }
            if (program == u"fc-cache"_s && fcCacheFails) {
                result.exitCode = 1;
                return result;
            }
            if (program == u"hyprctl"_s && hyprFails) {
                result.exitCode = hyprExitCode;
                return result;
            }
            result.succeeded = true;
            result.exitCode = 0;
            return result;
        };
    }
};

class TestFont : public QObject, protected Sandbox {
    Q_OBJECT

private:
    FakeRunner m_runner;

    static void writeText(const QString& path, const char* data) { writeFile(path, QByteArray(data)); }

    static void writeText(const QString& path, const QString& data) { writeFile(path, data.toUtf8()); }

    static parser::Context context(const QString& command, bool json = false) {
        return { .command = command, .json = json };
    }

    static Output runGet(const font::GetArgs& args, bool json = false) {
        return capture([&] {
            return font::get(args, context(u"caelestia font get"_s, json));
        });
    }

    static Output runSet(const font::SetArgs& args, bool json = false, font::CommandRunner runner = {}) {
        return capture([&] {
            return font::set(args, context(u"caelestia font set"_s, json), std::move(runner));
        });
    }

    static Output runApply(const font::ApplyArgs& args, bool json = false, font::CommandRunner runner = {}) {
        return capture([&] {
            return font::apply(args, context(u"caelestia font apply"_s, json), std::move(runner));
        });
    }

    static Output runHook(const font::HookArgs& args, bool json = false, font::CommandRunner runner = {}) {
        return capture([&] {
            return font::hook(args, context(u"caelestia font hook"_s, json), std::move(runner));
        });
    }

    static Output runTargets(bool json = false) {
        return capture([&] {
            return font::targets({}, context(u"caelestia font targets"_s, json));
        });
    }

    static void seedFonts(const QJsonObject& state) {
        writeFile(font::statePath(), QJsonDocument(state).toJson(QJsonDocument::Indented));
    }

    static void seedFonts(const QString& ui, const QString& mono, const QJsonObject& extra = {}) {
        auto state = extra;
        if (!ui.isNull())
            state.insert(u"ui"_s, ui);
        if (!mono.isNull())
            state.insert(u"mono"_s, mono);
        seedFonts(state);
    }

    static QJsonObject readFonts() { return QJsonDocument::fromJson(readFile(font::statePath()).toUtf8()).object(); }

    static QJsonObject readJsonFile(const QString& path) {
        return QJsonDocument::fromJson(readFile(path).toUtf8()).object();
    }

    void enableTargets(bool enabled = true) {
        const QStringList names = { u"gtk"_s, u"qt"_s, u"hypr"_s, u"fuzzel"_s, u"discord"_s, u"zed"_s };
        QJsonObject targets;
        for (const auto& name : names)
            targets.insert(name, enabled);
        const QJsonObject root{ { u"theme"_s, QJsonObject{ { u"targets"_s, targets } } } };
        writeFile(config::Config::configPath(), QJsonDocument(root).toJson(QJsonDocument::Compact));
        config::Config::instance().reload();
    }

    [[nodiscard]] QString configFile(const QString& relative) const {
        return QDir(path(u"config"_s)).filePath(relative);
    }

private slots:

    void initTestCase() { setupEnvironment(); }

    void init() {
        m_runner = FakeRunner{};
        QDir(path(u"config"_s)).removeRecursively();
        QDir(path(u".mozilla"_s)).removeRecursively();
        QDir(path(u".zen"_s)).removeRecursively();
        QDir(path(u"absolute-profile"_s)).removeRecursively();
        writeFile(config::Config::configPath(), k_configFixture);
        config::Config::instance().reload();
    }

    void getFailsWhenUnset() {
        const auto result = runGet({});
        QCOMPARE(result.exit, 1);
        QVERIFY(result.out.isEmpty());
        QCOMPARE(result.err, u"Font has not been set or is invalid\n"_s);
    }

    void getFailsWhenUnsetJson() {
        const auto result = runGet({}, true);
        QCOMPARE(result.exit, 1);
        QVERIFY(result.err.isEmpty());
        QCOMPARE(result.json().value(u"error"_s).toString(), u"Font has not been set or is invalid"_s);
    }

    void getFailsWhenStateIsEmptyOrInvalid() {
        writeText(font::statePath(), "{}");
        QCOMPARE(runGet({}).exit, 1);
        writeText(font::statePath(), R"({"ui":"","mono":""})");
        QCOMPARE(runGet({}).exit, 1);
        writeText(font::statePath(), "not json");
        QCOMPARE(runGet({}).exit, 1);
    }

    void getPrintsAllAndSingle() {
        seedFonts(u"Inter"_s, u"JetBrains Mono"_s);
        const auto all = runGet({});
        QCOMPARE(all.exit, 0);
        QVERIFY(all.err.isEmpty());
        QCOMPARE(all.out, u"UI: Inter\nMono: JetBrains Mono\n"_s);
        QCOMPARE(runGet({ .ui = true }).out, u"Inter\n"_s);
        QCOMPARE(runGet({ .mono = true }).out, u"JetBrains Mono\n"_s);
    }

    void getPrintsJson() {
        seedFonts(u"Inter"_s, u"JetBrains Mono"_s);
        const auto all = runGet({}, true);
        QCOMPARE(all.exit, 0);
        QCOMPARE(all.json(), (QJsonObject{ { u"ui"_s, u"Inter"_s }, { u"mono"_s, u"JetBrains Mono"_s } }));
        const auto single = runGet({ .mono = true }, true);
        QCOMPARE(single.json(), (QJsonObject{ { u"mono"_s, u"JetBrains Mono"_s } }));
    }

    void getFailsWhenRequestedRoleIsUnset() {
        seedFonts(u"Inter"_s, QString());
        QCOMPARE(runGet({ .mono = true }).exit, 1);
        QCOMPARE(runGet({}).out, u"UI: Inter\n"_s);
    }

    void setRequiresOptionFromParser() {
        const auto result = dispatch(font::parserNode(), { u"set"_s });
        QCOMPARE(result.exit, 2);
    }

    void setWritesStateWithoutApplying() {
        enableTargets();
        const auto result = runSet({ .ui = u"Inter"_s, .mono = u"JetBrains Mono"_s, .noApply = true });
        QCOMPARE(result.exit, 0);
        QVERIFY(result.err.isEmpty());
        QCOMPARE(result.out, u"UI font set to Inter\nMono font set to JetBrains Mono\n"_s);
        const auto state = readFonts();
        QCOMPARE(state.value(u"ui"_s).toString(), u"Inter"_s);
        QCOMPARE(state.value(u"mono"_s).toString(), u"JetBrains Mono"_s);
    }

    void setPreservesUnknownFieldsAndUnspecifiedRole() {
        seedFonts(QJsonObject{
            { u"ui"_s, u"Old"_s },
            { u"mono"_s, u"Old Mono"_s },
            { u"uiStyle"_s, u"old-style"_s },
            { u"disabledTargets"_s, QJsonArray{ u"gtk"_s } },
            { u"customThemes"_s, QJsonObject{ { u"theme"_s, u"value"_s } } },
        });
        const auto result = runSet({ .ui = u"  New UI  "_s, .noApply = true });
        QCOMPARE(result.exit, 0);
        const auto state = readFonts();
        QCOMPARE(state.value(u"ui"_s).toString(), u"New UI"_s);
        QCOMPARE(state.value(u"mono"_s).toString(), u"Old Mono"_s);
        QCOMPARE(state.value(u"uiStyle"_s).toString(), u"old-style"_s);
        QCOMPARE(state.value(u"disabledTargets"_s).toArray(), (QJsonArray{ u"gtk"_s }));
        QCOMPARE(state.value(u"customThemes"_s).toObject().value(u"theme"_s).toString(), u"value"_s);
    }

    void setDryRunWritesNothing() {
        enableTargets();
        writeText(configFile(u"caelestia/shell.json"_s), R"({"appearance":{"font":{"mono":{"family":"Old"}}}})");
        const auto result = runSet({ .ui = u"Inter"_s, .mono = u"Mono"_s, .dryRun = true }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        QVERIFY(!QFileInfo::exists(font::statePath()));
        QCOMPARE(readJsonFile(configFile(u"caelestia/shell.json"_s))
                     .value(u"appearance"_s)
                     .toObject()
                     .value(u"font"_s)
                     .toObject()
                     .value(u"mono"_s)
                     .toObject()
                     .value(u"family"_s)
                     .toString(),
            u"Old"_s);
        QVERIFY(m_runner.calls.isEmpty());
    }

    void setNoApplyDoesNotTouchTargets() {
        enableTargets();
        writeText(configFile(u"caelestia/shell.json"_s), R"({"appearance":{"font":{"mono":{"family":"Old"}}}})");
        const auto result = runSet({ .ui = u"Inter"_s, .mono = u"Mono"_s, .noApply = true }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        QVERIFY(QFileInfo::exists(font::statePath()));
        QVERIFY(m_runner.calls.isEmpty());
        QVERIFY(readFile(configFile(u"caelestia/shell.json"_s)).contains(u"Old"_s));
    }

    void setAppliesToTargetsAndRespectsDisabledTargets() {
        enableTargets();
        seedFonts(u"Old"_s, u"OldMono"_s, QJsonObject{ { u"disabledTargets"_s, QJsonArray{ u"GTK"_s } } });
        QDir().mkpath(configFile(u"gtk-3.0"_s));
        writeText(configFile(u"gtk-3.0/settings.ini"_s), u"[Settings]\ngtk-theme-name=Adwaita\n"_s);
        writeText(configFile(u"fuzzel/fuzzel.ini"_s), u"[main]\nfont=Old:size=15\n"_s);
        writeText(configFile(u"foot/foot.ini"_s), u"[main]\nfont=OldMono:size=15\n"_s);

        const auto result = runSet({ .ui = u"Inter"_s, .mono = u"Mono"_s }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        QVERIFY(!m_runner.calls.join(u' ').contains(u"gsettings"_s));
        QCOMPARE(readFile(configFile(u"fuzzel/fuzzel.ini"_s)), u"[main]\nfont=Inter:size=15\n"_s);
        QCOMPARE(readFile(configFile(u"foot/foot.ini"_s)), u"[main]\nfont=Mono:size=15\n"_s);
        QVERIFY(readFile(configFile(u"gtk-3.0/settings.ini"_s)).contains(u"gtk-theme-name=Adwaita"_s));
        QVERIFY(!readFile(configFile(u"gtk-3.0/settings.ini"_s)).contains(u"gtk-font-name"_s));
    }

    void setRejectsInvalidFamilies() {
        const QStringList invalid = {
            u""_s,
            u"   "_s,
            u"Foo\nBar"_s,
            u"Foo\rBar"_s,
            u"Foo\u0001Bar"_s,
            u"Foo\u007fBar"_s,
        };
        for (const auto& family : invalid) {
            const auto result = runSet({ .ui = family, .noApply = true });
            QCOMPARE(result.exit, 1);
            QVERIFY(!QFileInfo::exists(font::statePath()));
        }
        const auto json = runSet({ .mono = u"Bad\nMono"_s, .noApply = true }, true);
        QCOMPARE(json.exit, 1);
        QVERIFY(json.json().value(u"error"_s).toString().contains(u"invalid"_s));
    }

    void setRejectsUnknownTarget() {
        const auto result = runSet({ .ui = u"Inter"_s, .target = u"nope"_s, .noApply = true });
        QCOMPARE(result.exit, 1);
        QCOMPARE(result.err, u"Unknown target \"nope\"\n"_s);
        QVERIFY(!QFileInfo::exists(font::statePath()));
    }

    void setTargetAppliesOnlyChosenTarget() {
        enableTargets();
        writeText(configFile(u"fuzzel/fuzzel.ini"_s), u"[main]\nfont=Old:size=15\n"_s);
        writeText(configFile(u"foot/foot.ini"_s), u"[main]\nfont=OldMono:size=15\n"_s);
        writeText(configFile(u"caelestia/shell.json"_s), R"({"appearance":{"font":{"mono":{"family":"Old"}}}})");

        const auto result =
            runSet({ .ui = u"Inter"_s, .mono = u"Mono"_s, .target = u"foot"_s }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        QCOMPARE(readFile(configFile(u"foot/foot.ini"_s)), u"[main]\nfont=Mono:size=15\n"_s);
        QVERIFY(readFile(configFile(u"fuzzel/fuzzel.ini"_s)).contains(u"font=Old"_s));
        QVERIFY(readFile(configFile(u"caelestia/shell.json"_s)).contains(u"Old"_s));
    }

    void setJsonOutput() {
        const auto result = runSet({ .ui = u"Inter"_s, .mono = u"Mono"_s, .noApply = true }, true);
        QCOMPARE(result.exit, 0);
        const auto json = result.json();
        QCOMPARE(json.value(u"ui"_s).toString(), u"Inter"_s);
        QCOMPARE(json.value(u"mono"_s).toString(), u"Mono"_s);
        QVERIFY(json.value(u"applied"_s).toArray().isEmpty());
    }

    void setDispatchesFromParser() {
        const auto result = dispatch(font::parserNode(), { u"set"_s, u"-u"_s, u"Inter"_s, u"--no-apply"_s });
        QCOMPARE(result.exit, 0);
        QCOMPARE(result.out, u"UI font set to Inter\n"_s);
        QCOMPARE(readFonts().value(u"ui"_s).toString(), u"Inter"_s);
        QCOMPARE(dispatch(font::parserNode(), { u"set"_s, u"-u"_s, u"Inter"_s, u"--bogus"_s }).exit, 2);
    }

    void applyIsSafeNoOpWhenUnset() {
        enableTargets();
        const auto missing = runApply({}, false, m_runner.runner());
        QCOMPARE(missing.exit, 0);
        QVERIFY(missing.out.isEmpty());
        QVERIFY(missing.err.isEmpty());
        QVERIFY(m_runner.calls.isEmpty());

        const auto missingJson = runApply({}, true, m_runner.runner());
        QCOMPARE(missingJson.exit, 0);
        QVERIFY(missingJson.json().value(u"applied"_s).toArray().isEmpty());

        seedFonts(QJsonObject{});
        const auto empty = runApply({}, false, m_runner.runner());
        QCOMPARE(empty.exit, 0);
        QVERIFY(m_runner.calls.isEmpty());
    }

    void applyRejectsUnknownTarget() {
        const auto result = runApply({ .target = u"bogus"_s });
        QCOMPARE(result.exit, 1);
        QCOMPARE(result.err, u"Unknown target \"bogus\"\n"_s);
    }

    void applyRespectsDisabledTargetsAndIgnoresThemeTargetFlags() {
        enableTargets();
        seedFonts(u"Inter"_s, u"Mono"_s, QJsonObject{ { u"disabledTargets"_s, QJsonArray{ u"foot"_s } } });
        writeText(configFile(u"foot/foot.ini"_s), u"[main]\nfont=Old:size=15\n"_s);
        writeText(configFile(u"fuzzel/fuzzel.ini"_s), u"[main]\nfont=Old:size=15\n"_s);

        const auto disabled = runApply({}, true, m_runner.runner());
        QCOMPARE(disabled.exit, 0);
        const auto applied = disabled.json().value(u"applied"_s).toArray();
        QVERIFY(!applied.contains(QJsonValue{ u"foot"_s }));
        QVERIFY(applied.contains(QJsonValue{ u"fuzzel"_s }));
        QVERIFY(readFile(configFile(u"foot/foot.ini"_s)).contains(u"Old"_s));
        QVERIFY(readFile(configFile(u"fuzzel/fuzzel.ini"_s)).contains(u"font=Inter"_s));

        const auto root =
            QJsonObject{ { u"theme"_s, QJsonObject{ { u"targets"_s, QJsonObject{ { u"fuzzel"_s, false } } } } } };
        writeFile(config::Config::configPath(), QJsonDocument(root).toJson(QJsonDocument::Compact));
        config::Config::instance().reload();
        writeText(configFile(u"fuzzel/fuzzel.ini"_s), u"[main]\nfont=Old:size=15\n"_s);
        const auto flagOff = runApply({ .target = u"fuzzel"_s }, true, m_runner.runner());
        QCOMPARE(flagOff.exit, 0);
        QVERIFY(flagOff.json().value(u"applied"_s).toArray().contains(QJsonValue{ u"fuzzel"_s }));
        QVERIFY(readFile(configFile(u"fuzzel/fuzzel.ini"_s)).contains(u"font=Inter"_s));
    }

    void applyWarnsWhenExplicitTargetIsDisabled() {
        seedFonts(u"Inter"_s, u"Mono"_s, QJsonObject{ { u"disabledTargets"_s, QJsonArray{ u"foot"_s } } });
        writeText(configFile(u"foot/foot.ini"_s), u"[main]\nfont=Old:size=15\n"_s);
        const auto result = runApply({ .target = u"foot"_s }, true, m_runner.runner());
        QCOMPARE(result.exit, 0);
        const auto json = result.json();
        QVERIFY(json.value(u"applied"_s).toArray().isEmpty());
        QVERIFY(
            json.value(u"warnings"_s).toArray().contains(QJsonValue{ u"Target \"foot\" is disabled in fonts.json"_s }));
        QVERIFY(readFile(configFile(u"foot/foot.ini"_s)).contains(u"Old"_s));

        const auto plain = runApply({ .target = u"foot"_s }, false, m_runner.runner());
        QCOMPARE(plain.exit, 0);
        QCOMPARE(plain.err, u"Target \"foot\" is disabled in fonts.json\n"_s);
    }

    void hookTwoArgUpdatesRoleAndSkipsShell() {
        enableTargets();
        seedFonts(u"Old"_s, u"OldMono"_s);
        writeText(configFile(u"caelestia/shell.json"_s),
            R"({"appearance":{"font":{"mono":{"family":"ShellMono"},"body":{"family":"ShellBody"}}}})");
        writeText(configFile(u"fuzzel/fuzzel.ini"_s), u"[main]\nfont=Old:size=15\n"_s);

        const auto result = runHook({ .role = u"ui"_s, .rest = { u"Inter"_s } }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        QCOMPARE(result.out, u"UI font set to Inter\n"_s);
        const auto state = readFonts();
        QCOMPARE(state.value(u"ui"_s).toString(), u"Inter"_s);
        QCOMPARE(state.value(u"mono"_s).toString(), u"OldMono"_s);
        QVERIFY(!state.contains(u"uiStyle"_s));
        QVERIFY(readFile(configFile(u"caelestia/shell.json"_s)).contains(u"ShellMono"_s));
        QVERIFY(readFile(configFile(u"caelestia/shell.json"_s)).contains(u"ShellBody"_s));
        QCOMPARE(readFile(configFile(u"fuzzel/fuzzel.ini"_s)), u"[main]\nfont=Inter:size=15\n"_s);
    }

    void hookThreeArgStoresStyleAndSkipsShell() {
        enableTargets();
        seedFonts(u"Old"_s, u"OldMono"_s);
        writeText(configFile(u"caelestia/shell.json"_s),
            R"({"appearance":{"font":{"mono":{"family":"ShellMono"},"body":{"family":"ShellBody"}}}})");
        writeText(configFile(u"foot/foot.ini"_s), u"[main]\nfont=OldMono:size=15\n"_s);

        const auto result =
            runHook({ .role = u"mono"_s, .rest = { u"jetbrains"_s, u"JetBrains Mono"_s } }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        QCOMPARE(result.out, u"Mono font set to JetBrains Mono\n"_s);
        const auto state = readFonts();
        QCOMPARE(state.value(u"ui"_s).toString(), u"Old"_s);
        QCOMPARE(state.value(u"mono"_s).toString(), u"JetBrains Mono"_s);
        QCOMPARE(state.value(u"monoStyle"_s).toString(), u"jetbrains"_s);
        QCOMPARE(readFile(configFile(u"foot/foot.ini"_s)), u"[main]\nfont=JetBrains Mono:size=15\n"_s);
        QVERIFY(readFile(configFile(u"caelestia/shell.json"_s)).contains(u"ShellBody"_s));
    }

    void hookTwoArgClearsStaleStyle() {
        enableTargets();
        seedFonts(u"Old"_s, u"OldMono"_s);
        writeText(configFile(u"caelestia/shell.json"_s), u"{}"_s);
        const auto styled = runHook({ .role = u"ui"_s, .rest = { u"inter"_s, u"Inter"_s } }, false, m_runner.runner());
        QCOMPARE(styled.exit, 0);
        QCOMPARE(readFonts().value(u"uiStyle"_s).toString(), u"inter"_s);

        const auto plain = runHook({ .role = u"ui"_s, .rest = { u"New UI"_s } }, false, m_runner.runner());
        QCOMPARE(plain.exit, 0);
        const auto state = readFonts();
        QCOMPARE(state.value(u"ui"_s).toString(), u"New UI"_s);
        QVERIFY(!state.contains(u"uiStyle"_s));
        QVERIFY(!state.contains(u"monoStyle"_s));

        const auto styledMono =
            runHook({ .role = u"mono"_s, .rest = { u"jetbrains"_s, u"JetBrains Mono"_s } }, false, m_runner.runner());
        QCOMPARE(styledMono.exit, 0);
        const auto monoPlain = runHook({ .role = u"mono"_s, .rest = { u"Mono"_s } }, false, m_runner.runner());
        QCOMPARE(monoPlain.exit, 0);
        const auto finalState = readFonts();
        QCOMPARE(finalState.value(u"mono"_s).toString(), u"Mono"_s);
        QVERIFY(!finalState.contains(u"monoStyle"_s));
    }

    void hookRejectsInvalidArguments() {
        QCOMPARE(dispatch(font::parserNode(), { u"hook"_s, u"bogus"_s, u"Inter"_s }).exit, 2);
        QCOMPARE(runHook({ .role = u"ui"_s, .rest = {} }).exit, 2);
        QCOMPARE(runHook({ .role = u"ui"_s, .rest = { u"a"_s, u"b"_s, u"c"_s } }).exit, 2);
        QCOMPARE(runHook({ .role = u"ui"_s, .rest = { u"Bad\nFamily"_s } }).exit, 1);
        QVERIFY(!QFileInfo::exists(font::statePath()));
    }

    void targetsPlainAndJson() {
        enableTargets();
        seedFonts(QJsonObject{ { u"disabledTargets"_s, QJsonArray{ u"foot"_s } } });
        writeText(configFile(u"foot/foot.ini"_s), u"[main]\n"_s);
        writeText(configFile(u"zed/settings.json"_s), "{}\n");

        const auto jsonResult = runTargets(true);
        QCOMPARE(jsonResult.exit, 0);
        const auto targets = jsonResult.json().value(u"targets"_s).toArray();
        QCOMPARE(targets.size(), 11);
        const QStringList expected = {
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
        for (qsizetype i = 0; i < expected.size(); ++i)
            QCOMPARE(targets.at(i).toObject().value(u"name"_s).toString(), expected.at(i));

        const auto foot = targets.at(3).toObject();
        QCOMPARE(foot.value(u"enabled"_s).toBool(), false);
        QCOMPARE(foot.value(u"detected"_s).toBool(), true);
        const auto zed = targets.at(8).toObject();
        QCOMPARE(zed.value(u"enabled"_s).toBool(), true);
        QCOMPARE(zed.value(u"detected"_s).toBool(), true);
        const auto qt = targets.at(2).toObject();
        QVERIFY(!qt.value(u"detected"_s).toBool());

        const auto plain = runTargets(false);
        QCOMPARE(plain.exit, 0);
        QVERIFY(plain.out.startsWith(u"NAME"_s));
        QVERIFY(plain.out.contains(u"fontconfig"_s));
        QVERIFY(plain.out.contains(u"foot"_s));
    }

    void targetsFailsOnCorruptedFontsJson() {
        writeText(font::statePath(), "not json");
        const auto json = runTargets(true);
        QCOMPARE(json.exit, 1);
        QCOMPARE(json.json().value(u"error"_s).toString(), u"Font has not been set or is invalid"_s);
        const auto plain = runTargets(false);
        QCOMPARE(plain.exit, 1);
        QCOMPARE(plain.err, u"Font has not been set or is invalid\n"_s);

        QFile::remove(font::statePath());
        QCOMPARE(runTargets(true).exit, 0);
    }

    void fontconfigApplierEscapesXmlAndRunsFcCache() {
        enableTargets();
        seedFonts(u"A & B <C> \"D\""_s, u"M & N"_s);
        const auto result = runApply({ .target = u"fontconfig"_s }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        const auto content = readFile(configFile(u"fontconfig/fonts.conf"_s));
        QVERIFY(content.contains(u"<family>A &amp; B &lt;C&gt; &quot;D&quot;</family>"_s));
        QVERIFY(content.contains(u"<family>M &amp; N</family>"_s));
        QVERIFY(content.contains(u"<family>sans-serif</family>"_s));
        QVERIFY(content.contains(u"<family>system-ui</family>"_s));
        QVERIFY(content.contains(u"<family>ui-sans-serif</family>"_s));
        QVERIFY(content.contains(u"<family>Sans Serif</family>"_s));
        QVERIFY(content.contains(u"<family>monospace</family>"_s));
        QVERIFY(content.contains(u"<family>ui-monospace</family>"_s));
        QVERIFY(content.contains(u"<family>Monospace</family>"_s));
        QVERIFY(m_runner.calls.contains(u"fc-cache -f"_s));

        QFile::remove(configFile(u"fontconfig/fonts.conf"_s));
        m_runner.calls.clear();
        const auto dry = runApply({ .target = u"fontconfig"_s, .dryRun = true }, false, m_runner.runner());
        QCOMPARE(dry.exit, 0);
        QVERIFY(!QFileInfo::exists(configFile(u"fontconfig/fonts.conf"_s)));
        QVERIFY(m_runner.calls.isEmpty());
    }

    void gtkApplierPreservesSizesAndUpdatesIni() {
        enableTargets();
        seedFonts(u"Inter"_s, u"JetBrains Mono"_s);
        QDir().mkpath(configFile(u"gtk-3.0"_s));
        QDir().mkpath(configFile(u"gtk-4.0"_s));
        writeText(configFile(u"gtk-3.0/settings.ini"_s), u"[Settings]\ngtk-theme-name=Adwaita\n"_s);
        writeText(configFile(u"gtk-4.0/settings.ini"_s), u"[Settings]\ngtk-font-name=Old 9\n"_s);

        const auto result = runApply({ .target = u"gtk"_s }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        QVERIFY(m_runner.calls.contains(u"gsettings get org.gnome.desktop.interface font-name"_s));
        QVERIFY(m_runner.calls.contains(u"gsettings get org.gnome.desktop.interface monospace-font-name"_s));
        QVERIFY(m_runner.calls.contains(u"gsettings set org.gnome.desktop.interface font-name Inter 13"_s));
        QVERIFY(m_runner.calls.contains(
            u"gsettings set org.gnome.desktop.interface monospace-font-name JetBrains Mono 10"_s));
        QVERIFY(readFile(configFile(u"gtk-3.0/settings.ini"_s)).contains(u"[Settings]\ngtk-theme-name=Adwaita\n"_s));
        QVERIFY(readFile(configFile(u"gtk-3.0/settings.ini"_s)).contains(u"gtk-font-name=Inter 13"_s));
        QCOMPARE(readFile(configFile(u"gtk-4.0/settings.ini"_s)), u"[Settings]\ngtk-font-name=Inter 13\n"_s);

        m_runner.calls.clear();
        m_runner.gtkGetFails = true;
        const auto fallback = runApply({ .target = u"gtk"_s }, false, m_runner.runner());
        QCOMPARE(fallback.exit, 0);
        QVERIFY(m_runner.calls.contains(u"gsettings set org.gnome.desktop.interface font-name Inter 11"_s));
        QVERIFY(m_runner.calls.contains(
            u"gsettings set org.gnome.desktop.interface monospace-font-name JetBrains Mono 11"_s));
    }

    void qtApplierPreservesJson() {
        enableTargets();
        seedFonts(u"Inter"_s, u"JetBrains Mono"_s);
        writeText(configFile(u"qtengine/config.json"_s),
            R"({"theme":{"font":{"family":"Old","size":14,"italic":true},"fontFixed":{"family":"OldMono","size":12},"name":"Custom"},"other":1})");
        const auto result = runApply({ .target = u"qt"_s }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        const auto json = readJsonFile(configFile(u"qtengine/config.json"_s));
        const auto theme = json.value(u"theme"_s).toObject();
        QCOMPARE(theme.value(u"font"_s).toObject().value(u"family"_s).toString(), u"Inter"_s);
        QCOMPARE(theme.value(u"font"_s).toObject().value(u"size"_s).toInt(), 14);
        QCOMPARE(theme.value(u"font"_s).toObject().value(u"italic"_s).toBool(), true);
        QCOMPARE(theme.value(u"fontFixed"_s).toObject().value(u"family"_s).toString(), u"JetBrains Mono"_s);
        QCOMPARE(theme.value(u"fontFixed"_s).toObject().value(u"size"_s).toInt(), 12);
        QCOMPARE(theme.value(u"name"_s).toString(), u"Custom"_s);
        QCOMPARE(json.value(u"other"_s).toInt(), 1);
    }

    void footApplierPreservesSuffixAndInsertsDefault() {
        enableTargets();
        seedFonts(u"Inter"_s, u"Mono"_s);
        writeText(configFile(u"foot/foot.ini"_s), u"[main]\nfont=OldMono:size=15:antialias=true\npadding=2\n"_s);
        QCOMPARE(runApply({ .target = u"foot"_s }, false, m_runner.runner()).exit, 0);
        QCOMPARE(readFile(configFile(u"foot/foot.ini"_s)), u"[main]\nfont=Mono:size=15:antialias=true\npadding=2\n"_s);

        writeText(configFile(u"foot/foot.ini"_s), u"[main]\npadding=2\n"_s);
        QCOMPARE(runApply({ .target = u"foot"_s }, false, m_runner.runner()).exit, 0);
        QCOMPARE(readFile(configFile(u"foot/foot.ini"_s)), u"[main]\npadding=2\nfont=Mono:size=12\n"_s);
    }

    void footApplierRespectsSectionsAndColonFamily() {
        enableTargets();
        seedFonts(QString(), u"Mono:Test"_s);
        writeText(
            configFile(u"foot/foot.ini"_s), u"[csd]\nfont=CsdFont:size=99\n[main]\nfont = Old:size=15\npadding=2\n"_s);
        QCOMPARE(runApply({ .target = u"foot"_s }, false, m_runner.runner()).exit, 0);
        const auto expected = u"[csd]\nfont=CsdFont:size=99\n[main]\nfont=Mono\\:Test:size=15\npadding=2\n"_s;
        QCOMPARE(readFile(configFile(u"foot/foot.ini"_s)), expected);
        QCOMPARE(runApply({ .target = u"foot"_s }, false, m_runner.runner()).exit, 0);
        QCOMPARE(readFile(configFile(u"foot/foot.ini"_s)), expected);

        writeText(configFile(u"foot/foot.ini"_s), u"[csd]\nfont=CsdFont\n"_s);
        QCOMPARE(runApply({ .target = u"foot"_s }, false, m_runner.runner()).exit, 0);
        QCOMPARE(readFile(configFile(u"foot/foot.ini"_s)), u"font=Mono\\:Test:size=12\n[csd]\nfont=CsdFont\n"_s);
    }

    void fuzzelApplierPreservesSuffix() {
        enableTargets();
        seedFonts(u"Inter"_s, u"Mono"_s);
        writeText(configFile(u"fuzzel/fuzzel.ini"_s), u"[main]\nfont=Old:size=17:antialias=true\n"_s);
        QCOMPARE(runApply({ .target = u"fuzzel"_s }, false, m_runner.runner()).exit, 0);
        QCOMPARE(readFile(configFile(u"fuzzel/fuzzel.ini"_s)), u"[main]\nfont=Inter:size=17:antialias=true\n"_s);

        writeText(configFile(u"fuzzel/fuzzel.ini"_s), u"[main]\nlines=10\n"_s);
        QCOMPARE(runApply({ .target = u"fuzzel"_s }, false, m_runner.runner()).exit, 0);
        QCOMPARE(readFile(configFile(u"fuzzel/fuzzel.ini"_s)), u"[main]\nlines=10\nfont=Inter\n"_s);
    }

    void fuzzelApplierRespectsSectionsAndColonFamily() {
        enableTargets();
        seedFonts(u"UI:Test"_s, QString());
        writeText(configFile(u"fuzzel/fuzzel.ini"_s),
            u"[csd]\nfont=CsdFont:size=99\n[main]\nfont = Old:size=17\nlines=10\n"_s);
        QCOMPARE(runApply({ .target = u"fuzzel"_s }, false, m_runner.runner()).exit, 0);
        const auto expected = u"[csd]\nfont=CsdFont:size=99\n[main]\nfont=UI\\:Test:size=17\nlines=10\n"_s;
        QCOMPARE(readFile(configFile(u"fuzzel/fuzzel.ini"_s)), expected);
        QCOMPARE(runApply({ .target = u"fuzzel"_s }, false, m_runner.runner()).exit, 0);
        QCOMPARE(readFile(configFile(u"fuzzel/fuzzel.ini"_s)), expected);
    }

    void hyprApplierEscapesLuaAndReloads() {
        enableTargets();
        const QString family = u"Fo\"o\\Bar"_s;
        seedFonts(family, u"Mono"_s);
        writeText(configFile(u"hypr/hyprland/group.lua"_s),
            u"-- font_family = \"Commented\"\ngroup {\n  font_family = \"Old\",\n  other = true,\n}\n"_s);
        const auto result = runApply({ .target = u"hypr"_s }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        const auto expected =
            u"-- font_family = \"Commented\"\ngroup {\n  font_family = \"Fo\\\"o\\\\Bar\",\n  other = true,\n}\n"_s;
        QCOMPARE(readFile(configFile(u"hypr/hyprland/group.lua"_s)), expected);
        QVERIFY(m_runner.calls.contains(u"hyprctl reload"_s));

        QCOMPARE(runApply({ .target = u"hypr"_s }, false, m_runner.runner()).exit, 0);
        QCOMPARE(readFile(configFile(u"hypr/hyprland/group.lua"_s)), expected);

        m_runner.calls.clear();
        QFile::remove(configFile(u"hypr/hyprland/group.lua"_s));
        QCOMPARE(runApply({ .target = u"hypr"_s }, false, m_runner.runner()).exit, 0);
        QVERIFY(m_runner.calls.isEmpty());
    }

    void shellApplierPreservesSizesAndKeys() {
        enableTargets();
        seedFonts(u"Inter"_s, u"Mono"_s);
        writeText(configFile(u"caelestia/shell.json"_s),
            R"({"appearance":{"font":{"headline":{"family":"Old","large":{"size":30}},"body":{"family":"Old","small":{"size":12}},"clock":"Old","workspaces":"Old","mono":{"family":"OldMono"}},"other":true},"launcher":{"useFuzzy":true}})");
        const auto result = runApply({ .target = u"shell"_s }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        const auto root = readJsonFile(configFile(u"caelestia/shell.json"_s));
        const auto appearance = root.value(u"appearance"_s).toObject();
        const auto fontObj = appearance.value(u"font"_s).toObject();
        for (const auto& role : { u"headline"_s, u"title"_s, u"body"_s, u"label"_s })
            QCOMPARE(fontObj.value(role).toObject().value(u"family"_s).toString(), u"Inter"_s);
        QCOMPARE(fontObj.value(u"headline"_s).toObject().value(u"large"_s).toObject().value(u"size"_s).toInt(), 30);
        QCOMPARE(fontObj.value(u"body"_s).toObject().value(u"small"_s).toObject().value(u"size"_s).toInt(), 12);
        QCOMPARE(fontObj.value(u"clock"_s).toString(), u"Inter"_s);
        QCOMPARE(fontObj.value(u"workspaces"_s).toString(), u"Inter"_s);
        QCOMPARE(fontObj.value(u"mono"_s).toObject().value(u"family"_s).toString(), u"Mono"_s);
        QCOMPARE(appearance.value(u"other"_s).toBool(), true);
        QCOMPARE(root.value(u"launcher"_s).toObject().value(u"useFuzzy"_s).toBool(), true);

        QFile::remove(configFile(u"caelestia/shell.json"_s));
        QCOMPARE(runApply({ .target = u"shell"_s, .skipShell = true }, false, m_runner.runner()).exit, 0);
        QVERIFY(!QFileInfo::exists(configFile(u"caelestia/shell.json"_s)));

        QCOMPARE(runApply({ .target = u"shell"_s }, false, m_runner.runner()).exit, 0);
        QVERIFY(QFileInfo::exists(configFile(u"caelestia/shell.json"_s)));
        QCOMPARE(readJsonFile(configFile(u"caelestia/shell.json"_s))
                     .value(u"appearance"_s)
                     .toObject()
                     .value(u"font"_s)
                     .toObject()
                     .value(u"body"_s)
                     .toObject()
                     .value(u"family"_s)
                     .toString(),
            u"Inter"_s);
    }

    void discordApplierUpdatesThemesWithCssEscaping() {
        enableTargets();
        seedFonts(u"Inter \"X\""_s, u"Mono"_s);
        const auto theme = u":root {\n  --font: \"Old\";\n  --code-font: \"OldMono\";\n}\n"_s;
        writeText(configFile(u"Equicord/themes/caelestia.theme.css"_s), theme);
        writeText(configFile(u"vesktop/themes/caelestia.theme.css"_s), theme);
        const auto result = runApply({ .target = u"discord"_s }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        for (const auto& client : { u"Equicord"_s, u"vesktop"_s }) {
            const auto content = readFile(configFile(client + u"/themes/caelestia.theme.css"_s));
            QVERIFY(content.contains(u"--font: \"Inter \\\"X\\\"\";"_s));
            QVERIFY(content.contains(u"--code-font: \"Mono\";"_s));
        }
        QVERIFY(!QFileInfo::exists(configFile(u"legcord/themes/caelestia.theme.css"_s)));
    }

    void discordApplierIgnoresCssComments() {
        enableTargets();
        seedFonts(u"Inter"_s, u"Mono"_s);
        writeText(configFile(u"Equicord/themes/caelestia.theme.css"_s),
            u":root {\n  /* --font: \"Old\"; */\n  --font: \"Real\";\n  /* --code-font: \"OldMono\"; */\n  --code-font: \"RealMono\";\n}\n"_s);
        const auto result = runApply({ .target = u"discord"_s }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        const auto content = readFile(configFile(u"Equicord/themes/caelestia.theme.css"_s));
        QVERIFY(content.contains(u"/* --font: \"Old\"; */"_s));
        QVERIFY(content.contains(u"  --font: \"Inter\";\n"_s));
        QVERIFY(content.contains(u"/* --code-font: \"OldMono\"; */"_s));
        QVERIFY(content.contains(u"  --code-font: \"Mono\";\n"_s));

        writeText(
            configFile(u"Equicord/themes/caelestia.theme.css"_s), u":root {\n  /* --font: \"OnlyComment\"; */\n}\n"_s);
        QCOMPARE(runApply({ .target = u"discord"_s }, false, m_runner.runner()).exit, 0);
        QCOMPARE(readFile(configFile(u"Equicord/themes/caelestia.theme.css"_s)),
            u":root {\n  /* --font: \"OnlyComment\"; */\n}\n"_s);
    }

    void zedApplierPreservesJsoncComments() {
        enableTargets();
        seedFonts(u"Inter"_s, u"Mono"_s);
        writeText(configFile(u"zed/settings.json"_s),
            u"{\n  // UI settings\n  \"ui_font_family\": \"Old UI\",\n  \"buffer_font_family\": \"OldMono\", // inline\n  \"theme\": \"Catppuccin\"\n}\n"_s);
        QCOMPARE(runApply({ .target = u"zed"_s }, false, m_runner.runner()).exit, 0);
        const auto content = readFile(configFile(u"zed/settings.json"_s));
        QVERIFY(content.contains(u"// UI settings"_s));
        QVERIFY(content.contains(u"// inline"_s));
        QVERIFY(content.contains(u"\"ui_font_family\": \"Inter\""_s));
        QVERIFY(content.contains(u"\"buffer_font_family\": \"Mono\""_s));
        QVERIFY(content.contains(u"\"theme\": \"Catppuccin\""_s));

        writeText(configFile(u"zed/settings.json"_s), u"{\n  // comment\n  \"theme\": \"Catppuccin\"\n}\n"_s);
        QCOMPARE(runApply({ .target = u"zed"_s }, false, m_runner.runner()).exit, 0);
        const auto inserted = readFile(configFile(u"zed/settings.json"_s));
        QVERIFY(inserted.contains(u"// comment"_s));
        QVERIFY(inserted.contains(u"\"ui_font_family\": \"Inter\","_s));
        QVERIFY(inserted.contains(u"\"buffer_font_family\": \"Mono\","_s));
    }

    void jsoncScannerOnlyTouchesRootKeys() {
        enableTargets();
        seedFonts(u"Inter"_s, u"Mono"_s);

        writeText(configFile(u"zed/settings.json"_s),
            u"// leading comment { \"a\": 1 }\n{\n  // \"ui_font_family\": \"Commented\",\n  \"buffer_font_family\": null,\n  \"languages\": {\n    \"buffer_font_family\": \"Nested\"\n  },\n  \"theme\": \"Catppuccin\"\n}\n"_s);
        QCOMPARE(runApply({ .target = u"zed"_s }, false, m_runner.runner()).exit, 0);
        const auto zed = readFile(configFile(u"zed/settings.json"_s));
        QVERIFY(zed.startsWith(u"// leading comment { \"a\": 1 }\n"_s));
        QVERIFY(zed.contains(u"// \"ui_font_family\": \"Commented\","_s));
        QVERIFY(zed.contains(u"\"ui_font_family\": \"Inter\","_s));
        QVERIFY(zed.contains(u"\"buffer_font_family\": \"Mono\","_s));
        QVERIFY(zed.contains(u"\"languages\": {\n    \"buffer_font_family\": \"Nested\"\n  }"_s));
        QVERIFY(zed.contains(u"\"theme\": \"Catppuccin\""_s));
        QCOMPARE(zed.count(u"\"ui_font_family\""_s), 2);

        writeText(configFile(u"VSCodium/User/settings.json"_s),
            u"{\n  // \"editor.fontFamily\": \"Commented\",\n  \"[markdown]\": {\n    \"editor.fontFamily\": \"Nested\"\n  },\n  \"editor.fontFamily\": null,\n  \"terminal.integrated.fontFamily\": \"Old\",\n  \"editor.fontSize\": 14\n}\n"_s);
        QCOMPARE(runApply({ .target = u"vscode"_s }, false, m_runner.runner()).exit, 0);
        const auto vscode = readFile(configFile(u"VSCodium/User/settings.json"_s));
        QVERIFY(vscode.contains(u"// \"editor.fontFamily\": \"Commented\","_s));
        QVERIFY(vscode.contains(u"\"[markdown]\": {\n    \"editor.fontFamily\": \"Nested\"\n  }"_s));
        QVERIFY(vscode.contains(u"\"editor.fontFamily\": \"Mono\""_s));
        QVERIFY(vscode.contains(u"\"terminal.integrated.fontFamily\": \"Mono\""_s));
        QVERIFY(vscode.contains(u"\"editor.fontSize\": 14"_s));
    }

    void vscodeApplierPreservesJsoncComments() {
        enableTargets();
        seedFonts(u"Inter"_s, u"Mono"_s);
        writeText(configFile(u"VSCodium/User/settings.json"_s),
            u"{\n  // Editor config\n  \"editor.fontFamily\": \"Old\",\n  \"terminal.integrated.fontFamily\": \"OldT\",\n  \"editor.fontSize\": 14\n}\n"_s);
        writeText(configFile(u"Code - OSS/User/settings.json"_s), u"{\n  // OSS\n  \"editor.fontSize\": 13\n}\n"_s);
        QCOMPARE(runApply({ .target = u"vscode"_s }, false, m_runner.runner()).exit, 0);
        const auto vscodium = readFile(configFile(u"VSCodium/User/settings.json"_s));
        QVERIFY(vscodium.contains(u"// Editor config"_s));
        QVERIFY(vscodium.contains(u"\"editor.fontFamily\": \"Mono\""_s));
        QVERIFY(vscodium.contains(u"\"terminal.integrated.fontFamily\": \"Mono\""_s));
        QVERIFY(vscodium.contains(u"\"editor.fontSize\": 14"_s));
        const auto oss = readFile(configFile(u"Code - OSS/User/settings.json"_s));
        QVERIFY(oss.contains(u"// OSS"_s));
        QVERIFY(oss.contains(u"\"editor.fontFamily\": \"Mono\","_s));
        QVERIFY(oss.contains(u"\"terminal.integrated.fontFamily\": \"Mono\","_s));
        QVERIFY(oss.contains(u"\"editor.fontSize\": 13"_s));
    }

    void firefoxApplierDiscoversProfilesAndWritesIdempotentBlock() {
        enableTargets();
        const QString ui = u"Inter \"X\"\\Y"_s;
        seedFonts(ui, u"Mono"_s);

        const auto profileIni = configFile(u"mozilla/firefox/abc.default"_s);
        QDir().mkpath(profileIni);
        writeText(profileIni + u"/prefs.js"_s, u"// prefs\n"_s);
        const auto profileSubdir = configFile(u"mozilla/firefox/xyz.default-release"_s);
        QDir().mkpath(profileSubdir);
        writeText(profileSubdir + u"/prefs.js"_s, u"// prefs\n"_s);
        writeText(configFile(u"mozilla/firefox/profiles.ini"_s),
            u"[Profile0]\nName=default\nIsRelative=1\nPath=abc.default\n\n[Profile1]\nName=other\nIsRelative=0\nPath="_s +
                path(u"absolute-profile"_s) + u"\n"_s);
        QDir().mkpath(path(u"absolute-profile"_s));
        writeText(path(u"absolute-profile/prefs.js"_s), u"// prefs\n"_s);

        const auto zenProfile = configFile(u"zen/zen.default"_s);
        QDir().mkpath(zenProfile);
        writeText(zenProfile + u"/prefs.js"_s, u"// prefs\n"_s);
        writeText(configFile(u"zen/profiles.ini"_s), u"[Profile0]\nName=default\nIsRelative=1\nPath=zen.default\n"_s);

        const auto homeFirefox = QDir(path(u".mozilla/firefox"_s)).filePath(u"home.default"_s);
        QDir().mkpath(homeFirefox);
        writeText(homeFirefox + u"/prefs.js"_s, u"// prefs\n"_s);
        writeText(homeFirefox + u"/user.js"_s, u"user_pref(\"custom.keep\", true);\n"_s);

        const auto result = runApply({ .target = u"firefox"_s }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        QVERIFY(m_runner.calls.isEmpty());

        const QStringList userJsPaths = {
            profileIni + u"/user.js"_s,
            profileSubdir + u"/user.js"_s,
            path(u"absolute-profile/user.js"_s),
            zenProfile + u"/user.js"_s,
            homeFirefox + u"/user.js"_s,
        };
        for (const auto& userJs : userJsPaths) {
            const auto content = readFile(userJs);
            QVERIFY2(!content.isEmpty(), qPrintable(userJs));
            QVERIFY(content.contains(u"// caelestia-font start (managed by caelestia-font)\n"_s));
            QVERIFY(content.contains(u"user_pref(\"font.name.sans-serif.x-western\", \"Inter \\\"X\\\"\\\\Y\");"_s));
            QVERIFY(content.contains(u"user_pref(\"font.name.monospace.x-western\", \"Mono\");"_s));
            QVERIFY(content.contains(u"// caelestia-font end\n"_s));
        }
        QVERIFY(readFile(homeFirefox + u"/user.js"_s).startsWith(u"user_pref(\"custom.keep\", true);\n"_s));

        const auto before = readFile(profileIni + u"/user.js"_s);
        const auto second = runApply({ .target = u"firefox"_s }, false, m_runner.runner());
        QCOMPARE(second.exit, 0);
        const auto after = readFile(profileIni + u"/user.js"_s);
        QCOMPARE(after, before);
        QCOMPARE(after.count(u"// caelestia-font start"_s), 1);
    }

    void firefoxApplierHandlesCrlfAndMonoOnly() {
        enableTargets();
        seedFonts(u"Inter"_s, u"Mono"_s);
        const auto profile = configFile(u"mozilla/firefox/abc.default"_s);
        QDir().mkpath(profile);
        writeText(profile + u"/prefs.js"_s, u"// prefs\n"_s);
        writeText(configFile(u"mozilla/firefox/profiles.ini"_s),
            u"[Profile0]\nName=default\nIsRelative=1\nPath=abc.default\n"_s);
        writeText(profile + u"/user.js"_s, u"user_pref(\"custom.keep\", true);\r\n"
                                           u"// caelestia-font start (managed by caelestia-font)\r\n"
                                           u"user_pref(\"font.name.sans-serif.x-western\", \"Stale\");\r\n"
                                           u"// caelestia-font end\r\n"_s);
        const auto first = runApply({ .target = u"firefox"_s }, false, m_runner.runner());
        QCOMPARE(first.exit, 0);
        const auto once = readFile(profile + u"/user.js"_s);
        QCOMPARE(once.count(u"// caelestia-font start"_s), 1);
        QVERIFY(once.contains(u"user_pref(\"custom.keep\", true);"_s));
        QVERIFY(once.contains(u"\"font.name.sans-serif.x-western\", \"Inter\""));
        const auto second = runApply({ .target = u"firefox"_s }, false, m_runner.runner());
        QCOMPARE(second.exit, 0);
        const auto twice = readFile(profile + u"/user.js"_s);
        QCOMPARE(twice, once);
        QCOMPARE(twice.count(u"// caelestia-font start"_s), 1);

        seedFonts(QString(), u"Mono"_s);
        QFile::remove(profile + u"/user.js"_s);
        const auto mono = runApply({ .target = u"firefox"_s }, false, m_runner.runner());
        QCOMPARE(mono.exit, 0);
        const auto monoContent = readFile(profile + u"/user.js"_s);
        QVERIFY(monoContent.contains(u"user_pref(\"font.name.monospace.x-western\", \"Mono\");"_s));
        QVERIFY(!monoContent.contains(u"font.default.x-western"_s));
        QVERIFY(!monoContent.contains(u"font.name.sans-serif"_s));
    }

    void writeAtomicPreservesSymlinks() {
        const auto dir = path(u"symlink-test"_s);
        QDir().mkpath(dir);
        const auto target = QDir(dir).filePath(u"target.txt"_s);
        const auto link = QDir(dir).filePath(u"link.txt"_s);
        writeFile(target, "old");
        QVERIFY(QFile::link(QDir(dir).relativeFilePath(target), link));
        QVERIFY(QFileInfo(link).isSymLink());

        QString error;
        QVERIFY2(font::writeAtomic(link, "new", &error), qPrintable(error));
        QVERIFY(QFileInfo(link).isSymLink());
        QCOMPARE(readFile(target), u"new"_s);
        QCOMPARE(readFile(link), u"new"_s);
    }

    void externalCommandFailuresProduceWarnings() {
        seedFonts(u"Inter"_s, u"Mono"_s);
        writeText(configFile(u"fuzzel/fuzzel.ini"_s), u"[main]\nfont=Old\n"_s);
        writeText(configFile(u"hypr/hyprland/group.lua"_s), u"group {\n  font_family = \"Old\",\n}\n"_s);

        m_runner.gsettingsSetFails = true;
        const auto gtk = runApply({ .target = u"gtk"_s }, true, m_runner.runner());
        QCOMPARE(gtk.exit, 0);
        QVERIFY(gtk.json()
                .value(u"warnings"_s)
                .toArray()
                .contains(QJsonValue{ u"gsettings set failed with exit code 1"_s }));

        m_runner = FakeRunner{};
        m_runner.fcCacheFails = true;
        const auto fontconfig = runApply({ .target = u"fontconfig"_s }, true, m_runner.runner());
        QCOMPARE(fontconfig.exit, 0);
        QVERIFY(fontconfig.json()
                .value(u"warnings"_s)
                .toArray()
                .contains(QJsonValue{ u"fc-cache failed with exit code 1"_s }));

        m_runner = FakeRunner{};
        m_runner.hyprFails = true;
        m_runner.hyprExitCode = 1;
        const auto hypr = runApply({ .target = u"hypr"_s }, true, m_runner.runner());
        QCOMPARE(hypr.exit, 0);
        QVERIFY(hypr.json()
                .value(u"warnings"_s)
                .toArray()
                .contains(QJsonValue{ u"hyprctl reload failed with exit code 1"_s }));

        m_runner = FakeRunner{};
        m_runner.hyprFails = true;
        m_runner.hyprExitCode = -1;
        const auto hyprMissing = runApply({ .target = u"hypr"_s }, true, m_runner.runner());
        QCOMPARE(hyprMissing.exit, 0);
        QVERIFY(!hyprMissing.json().contains(u"warnings"_s));
    }

    void discordIgnoresLongerVariablePrefix() {
        enableTargets();
        seedFonts(u"Inter"_s, u"JetBrains Mono"_s);
        const auto themePath = configFile(u"vesktop/themes/caelestia.theme.css"_s);
        writeText(themePath, ":root {\n"
                             "  --my--font: \"KeepMe\";\n"
                             "  --custom--code-font: \"KeepMono\";\n"
                             "  --font: \"Old\";\n"
                             "  --code-font: \"OldMono\";\n"
                             "}\n");

        const auto result = runApply({ .target = u"discord"_s }, false, m_runner.runner());
        QCOMPARE(result.exit, 0);
        const auto content = readFile(themePath);
        QVERIFY(content.contains(u"--my--font: \"KeepMe\";"_s));
        QVERIFY(content.contains(u"--custom--code-font: \"KeepMono\";"_s));
        QVERIFY(content.contains(u"--font: \"Inter\";"_s));
        QVERIFY(content.contains(u"--code-font: \"JetBrains Mono\";"_s));
    }

    void jsoncDoesNotDuplicateNonScalarKeyAndHandlesEmptyRoot() {
        enableTargets();
        seedFonts(u"Inter"_s, u"JetBrains Mono"_s);
        const auto zedPath = configFile(u"zed/settings.json"_s);
        writeText(zedPath, "{}");
        const auto zedRes = runApply({ .target = u"zed"_s }, false, m_runner.runner());
        QCOMPARE(zedRes.exit, 0);
        const auto zedParsed = QJsonDocument::fromJson(readFile(zedPath).toUtf8());
        QVERIFY(zedParsed.isObject());
        QCOMPARE(zedParsed.object().value(u"ui_font_family"_s).toString(), u"Inter"_s);
        QCOMPARE(zedParsed.object().value(u"buffer_font_family"_s).toString(), u"JetBrains Mono"_s);

        const auto codePath = configFile(u"Code/User/settings.json"_s);
        const QString nonScalar =
            u"{\n  \"editor.fontFamily\": [\"Custom\"],\n  \"terminal.integrated.fontFamily\": \"Old\"\n}\n"_s;
        writeText(codePath, nonScalar);
        const auto codeRes = runApply({ .target = u"vscode"_s }, false, m_runner.runner());
        QCOMPARE(codeRes.exit, 0);
        const auto updated = readFile(codePath);
        QCOMPARE(updated.count(u"\"editor.fontFamily\""_s), 1);
        QVERIFY(updated.contains(u"\"editor.fontFamily\": [\"Custom\"]"_s));
        QVERIFY(updated.contains(u"\"terminal.integrated.fontFamily\": \"JetBrains Mono\""_s));
    }

    void parserDispatchesFontCommands() {
        seedFonts(u"Inter"_s, u"Mono"_s);
        const auto getResult = dispatch(font::parserNode(), { u"get"_s, u"-u"_s });
        QCOMPARE(getResult.exit, 0);
        QCOMPARE(getResult.out, u"Inter\n"_s);
        const auto getJson = dispatch(font::parserNode(), { u"get"_s, u"-m"_s, u"-j"_s });
        QCOMPARE(getJson.exit, 0);
        QCOMPARE(QJsonDocument::fromJson(getJson.out.toUtf8()).object().value(u"mono"_s).toString(), u"Mono"_s);

        const auto applyUnknown = dispatch(font::parserNode(), { u"apply"_s, u"-t"_s, u"nope"_s });
        QCOMPARE(applyUnknown.exit, 1);
        const auto targetsResult = dispatch(font::parserNode(), { u"targets"_s });
        QCOMPARE(targetsResult.exit, 0);
        QVERIFY(targetsResult.out.contains(u"fontconfig"_s));
        QCOMPARE(dispatch(font::parserNode(), { u"get"_s, u"extra"_s }).exit, 2);
        QCOMPARE(dispatch(font::parserNode(), { u"unknown"_s }).exit, 2);
    }
};

} // namespace

QTEST_GUILESS_MAIN(TestFont)

#include "font_test.moc"
