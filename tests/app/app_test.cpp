#include <qtest.h>

#include "app/app.hpp"
#include "common.hpp"

using namespace caelestia::cli::test;
namespace app = caelestia::cli::app;

namespace {

class TestApp : public QObject {
    Q_OBJECT

private:
    static bool onlyKnown(const QString& program) { return program == u"known"_s; }

private slots:

    void appendsExtraArgsToConfiguredArgv() {
        const auto result = app::resolve(u"editor"_s, { u"known"_s, u"--flag"_s }, { u"-c"_s, u"a b"_s }, onlyKnown);
        QCOMPARE(result, (QStringList{ u"known"_s, u"--flag"_s, u"-c"_s, u"a b"_s }));
    }

    void shellFallsBackToEnvShellKeepingArgs() {
        qputenv("SHELL", "/bin/envshell");
        const auto result = app::resolve(u"shell"_s, { u"missing"_s, u"-l"_s }, { u"-c"_s, u"echo hi"_s }, onlyKnown);
        QCOMPARE(result, (QStringList{ u"/bin/envshell"_s, u"-c"_s, u"echo hi"_s }));
    }

    void shellFallsBackToBinShWhenEnvEmpty() {
        qputenv("SHELL", "");
        const auto result = app::resolve(u"shell"_s, { u"missing"_s }, { u"-i"_s }, onlyKnown);
        QCOMPARE(result, (QStringList{ u"/bin/sh"_s, u"-i"_s }));

        qunsetenv("SHELL");
        QCOMPARE(app::resolve(u"shell"_s, {}, {}, onlyKnown), QStringList{ u"/bin/sh"_s });
    }

    void otherAppsFailWhenProgramMissing() {
        QVERIFY(!app::resolve(u"browser"_s, { u"missing"_s }, { u"x"_s }, onlyKnown));
    }

    void emptyConfiguredArgvIsMissing() { QVERIFY(!app::resolve(u"terminal"_s, {}, {}, onlyKnown)); }

    void shellExecQuotesCommandIntoOneArg() {
        const auto result = app::shellExec({ u"fish"_s, u"-l"_s }, { u"micro"_s, u"a b"_s, u"it's"_s });
        QCOMPARE(result, (QStringList{ u"fish"_s, u"-l"_s, u"-ic"_s, u"exec 'micro' 'a b' 'it'\\''s'"_s }));
    }

    void execWithoutCommandIsUsageError() { QCOMPARE(dispatch(app::parserNode(), { u"-e"_s, u"terminal"_s }).exit, 2); }

    void execWithNonTerminalAppIsUsageError() {
        QCOMPARE(dispatch(app::parserNode(), { u"-e"_s, u"browser"_s, u"micro"_s }).exit, 2);
    }

    void unknownAppIsUsageError() {
        const auto result = dispatch(app::parserNode(), { u"nope"_s });
        QCOMPARE(result.exit, 2);
        QVERIFY(result.err.contains(u"invalid choice"_s));
    }

    void missingAppIsUsageError() { QCOMPARE(dispatch(app::parserNode(), {}).exit, 2); }
};

} // namespace

QTEST_GUILESS_MAIN(TestApp)

#include "app_test.moc"
