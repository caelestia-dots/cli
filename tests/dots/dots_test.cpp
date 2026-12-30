#include <qdir.h>
#include <qfile.h>
#include <qjsonarray.h>
#include <qjsondocument.h>
#include <qjsonobject.h>
#include <qprocess.h>
#include <qstandardpaths.h>
#include <qtest.h>

#include <caelestia/config/config.hpp>
#include <caelestia/dots/config.hpp>
#include <caelestia/dots/state.hpp>
#include <sys/stat.h>

#include <memory>

#include "dots/dots.hpp"
#include "common.hpp"
#include "fixture.hpp"

using namespace caelestia::cli::test;
namespace dots = caelestia::cli::dots;
namespace lib = caelestia::dots;

namespace {

constexpr auto k_manifest = R"(
version = 1

[[groups]]
name = "a"
default = ["one"]
min = 0
max = 2
[[groups.members]]
name = "one"
[[groups.members.entries]]
src = "files/one.txt"
dest = "$HOME/deploy/one.txt"
[[groups.members]]
name = "two"
[[groups.members.entries]]
src = "files/two.txt"
dest = "$HOME/deploy/two.txt"

[[groups]]
name = "b"
default = ["three"]
min = 1
max = 1
[[groups.members]]
name = "three"
[[groups.members.entries]]
src = "files/three.txt"
dest = "$HOME/deploy/three.txt"

[[groups]]
name = "c"
app = "browser"
default = ["web"]
min = 0
max = 1
[[groups.members]]
name = "web"
exec = ["web"]
)";

class Environment : public Sandbox {
public:
    void setup() { setupEnvironment(); }

    [[nodiscard]] QString at(const QString& name) const { return path(name); }
};

constexpr auto k_fakeFlatpak = R"(PATH=/usr/bin:/bin
echo "flatpak $*" >> "$FAKE_FLATPAK_LOG"
case " $* " in
    *" list "*"--user"*) cat "$FAKE_FLATPAK_USER_LIST" ;;
    *" list "*) cat "$FAKE_FLATPAK_LIST" ;;
    *" remote-ls "*"--user"*) cat "$FAKE_FLATPAK_USER_UPDATES" ;;
    *" remote-ls "*) cat "$FAKE_FLATPAK_UPDATES" ;;
    *" update "*) echo "updating $*" ;;
esac
)";

class TestDots : public QObject {
    Q_OBJECT

private:
    std::unique_ptr<FixtureRepo> m_repo;
    std::unique_ptr<Environment> m_env;
    std::unique_ptr<QTemporaryDir> m_cwd;
    QString m_originalCwd;
    QString m_originalPath;
    QString m_firstRev;

    static QHash<QString, QByteArray> files(const QByteArray& one) {
        return {
            { u"manifest.toml"_s, k_manifest },
            { u"files/one.txt"_s, one },
            { u"files/two.txt"_s, "two v1" },
            { u"files/three.txt"_s, "three v1" },
        };
    }

    [[nodiscard]] QString deployed(const QString& name) const { return m_env->at(u"deploy/"_s + name + u".txt"_s); }

    [[nodiscard]] QString configFile(const QJsonObject& groups, bool withSource = true) const {
        QJsonObject root{ { u"version"_s, 1 }, { u"groups"_s, groups } };
        if (withSource)
            root.insert(u"source"_s, QJsonObject{ { u"url"_s, m_repo->remote }, { u"branch"_s, u"main"_s } });
        const auto file = m_env->at(u"setup-config.json"_s);
        writeFile(file, QJsonDocument(root).toJson());
        return file;
    }

    [[nodiscard]] static QJsonObject picks(const QString& group, const QStringList& members) {
        return { { group, QJsonArray::fromStringList(members) } };
    }

    [[nodiscard]] static Output run(dots::Command command, dots::Args args) {
        args.noConfirm = true;
        args.noUpgrade = true;
        return capture([&] {
            return dots::run(command, args);
        });
    }

    static void verifyFailedWith(const Output& result, const QString& text) {
        QVERIFY2(result.exit != 0, qPrintable(result.out));
        QVERIFY2((result.err + result.out).contains(text), qPrintable(result.err + result.out));
    }

    [[nodiscard]] static QByteArray bytes(const QString& path) {
        QFile file(path);
        return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray();
    }

    void setupFakeFlatpak(const QByteArray& installed = "[]", const QByteArray& updates = "[]",
        const QByteArray& userInstalled = "[]", const QByteArray& userUpdates = "[]") {
        const auto bin = m_env->at(u"bin"_s);
        QVERIFY(QDir().mkpath(bin));
        const auto flatpak = bin + u"/flatpak"_s;
        writeFile(flatpak, QByteArray("#!/bin/sh\n") + k_fakeFlatpak);
        QCOMPARE(chmod(flatpak.toUtf8().constData(), 0755), 0);

        if (const auto git = QStandardPaths::findExecutable(u"git"_s); !git.isEmpty())
            QVERIFY(QFile::link(git, bin + u"/git"_s));

        const auto file = [this](const QString& name, const QByteArray& data) {
            const auto path = m_env->at(name);
            writeFile(path, data);
            return path;
        };
        const auto log = m_env->at(u"flatpak.log"_s);
        QFile::remove(log);
        qputenv("FAKE_FLATPAK_LOG", log.toUtf8());
        qputenv("FAKE_FLATPAK_LIST", file(u"flatpak-list.json"_s, installed).toUtf8());
        qputenv("FAKE_FLATPAK_UPDATES", file(u"flatpak-updates.json"_s, updates).toUtf8());
        qputenv("FAKE_FLATPAK_USER_LIST", file(u"flatpak-user-list.json"_s, userInstalled).toUtf8());
        qputenv("FAKE_FLATPAK_USER_UPDATES", file(u"flatpak-user-updates.json"_s, userUpdates).toUtf8());
        qputenv("PATH", bin.toUtf8());
    }

    [[nodiscard]] QString flatpakLog() const { return readFile(m_env->at(u"flatpak.log"_s)); }

    [[nodiscard]] static Output runUpdate(bool noFlatpak = false) {
        dots::Args args;
        args.noConfirm = true;
        args.noFlatpak = noFlatpak;
        return capture([&] {
            return dots::run(dots::Command::Update, args);
        });
    }

    void installWithoutBackup() {
        const auto result = run(dots::Command::Install, { .config = configFile({}), .noBackup = true });
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));
    }

    void commitOne(const QByteArray& content) { std::ignore = m_repo->commit(files(content), u"change"_s); }

private slots:

    void init() {
        m_repo = std::make_unique<FixtureRepo>();
        m_firstRev = m_repo->commit(files("one v1"), u"initial"_s);
        m_env = std::make_unique<Environment>();
        m_env->setup();
        m_cwd = std::make_unique<QTemporaryDir>();
        QVERIFY(m_cwd->isValid());
        m_originalCwd = QDir::currentPath();
        m_originalPath = qEnvironmentVariable("PATH");
        QVERIFY(QDir::setCurrent(m_cwd->path()));
    }

    void cleanup() {
        qputenv("PATH", m_originalPath.toUtf8());
        QVERIFY(QDir::setCurrent(m_originalCwd));
        QFile::setPermissions(m_cwd->path(), QFile::ReadOwner | QFile::WriteOwner | QFile::ExeOwner);
        m_cwd.reset();
        m_env.reset();
        m_repo.reset();
    }

    void editWithoutSetupFails() {
        const auto result = run(dots::Command::Edit, { .config = configFile(picks(u"a"_s, { u"two"_s })) });
        verifyFailedWith(result, u"dots not installed yet"_s);
        QVERIFY(!QFile::exists(lib::configPath()));
    }

    void updateWithoutSetupFails() { verifyFailedWith(run(dots::Command::Update, {}), u"dots not installed yet"_s); }

    void installDeploysDefaults() {
        installWithoutBackup();
        QVERIFY(QFile::exists(deployed(u"one"_s)));
        QVERIFY(QFile::exists(deployed(u"three"_s)));
        QVERIFY(!QFile::exists(deployed(u"two"_s)));
        QCOMPARE(lib::loadState().enabled, (QStringList{ u"one"_s, u"three"_s, u"web"_s }));
    }

    void installOverwritesDifferingFile() {
        writeFile(deployed(u"one"_s), "mine");
        installWithoutBackup();
        QCOMPARE(bytes(deployed(u"one"_s)), QByteArray("one v1"));
        QVERIFY(!QFile::exists(deployed(u"one"_s) + u".new"_s));
    }

    void installBacksUpOverwrittenFiles() {
        writeFile(deployed(u"one"_s), "mine");
        const auto result = run(dots::Command::Install, { .config = configFile({}) });
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));

        const auto archive = QDir::current().filePath(u"caelestia-backup.tar.zst"_s);
        QVERIFY(QFile::exists(archive));
        QProcess tar;
        tar.start(u"tar"_s, { u"-xOf"_s, archive });
        QVERIFY(tar.waitForFinished());
        QVERIFY(tar.readAllStandardOutput().contains("mine"));
        QCOMPARE(bytes(deployed(u"one"_s)), QByteArray("one v1"));
    }

    void installFailsWhenBackupExists() {
        writeFile(deployed(u"one"_s), "mine");
        writeFile(QDir::current().filePath(u"caelestia-backup.tar.zst"_s), "old archive");
        const auto result = run(dots::Command::Install, { .config = configFile({}) });
        verifyFailedWith(result, u"a backup already exists"_s);
        QCOMPARE(bytes(deployed(u"one"_s)), QByteArray("mine"));
        QVERIFY(!QFile::exists(lib::configPath()));
    }

    static void setConfiguredBrowser() {
        writeFile(caelestia::config::Config::configPath(), R"({"apps":{"browser":["mine"]}})");
        caelestia::config::Config::instance().reload();
    }

    static QStringList configuredBrowser() {
        caelestia::config::Config::instance().reload();
        return caelestia::config::Config::instance().apps().browser();
    }

    void installOverwritesDefaultApps() {
        setConfiguredBrowser();
        const auto result = run(dots::Command::Install, { .config = configFile({}), .noBackup = true });
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));
        QVERIFY(result.out.contains(u"browser"_s));
        QCOMPARE(configuredBrowser(), (QStringList{ u"web"_s }));
    }

    void failedApplyLeavesConfigUntouched() {
        setConfiguredBrowser();
        const auto deployDir = m_env->at(u"deploy"_s);
        QVERIFY(QDir().mkpath(deployDir));
        QVERIFY(QFile::setPermissions(deployDir, QFile::ReadOwner | QFile::ExeOwner));

        const auto result = run(dots::Command::Install, { .config = configFile({}), .noBackup = true });
        QFile::setPermissions(deployDir, QFile::ReadOwner | QFile::WriteOwner | QFile::ExeOwner);
        if (result.exit == 0)
            QSKIP("permissions are not enforced");

        QVERIFY(!QFile::exists(lib::configPath()));
        QCOMPARE(configuredBrowser(), (QStringList{ u"mine"_s }));
    }

    void installBacksUpConfig() {
        setConfiguredBrowser();
        const auto result = run(dots::Command::Install, { .config = configFile({}) });
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));

        QProcess tar;
        tar.start(u"tar"_s, { u"-xOf"_s, QDir::current().filePath(u"caelestia-backup.tar.zst"_s) });
        QVERIFY(tar.waitForFinished());
        QVERIFY(tar.readAllStandardOutput().contains("mine"));
    }

    void editKeepsConfiguredApps() {
        installWithoutBackup();
        setConfiguredBrowser();

        const auto result = run(dots::Command::Edit, { .config = configFile(picks(u"a"_s, { u"two"_s }), false) });
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));
        QCOMPARE(configuredBrowser(), (QStringList{ u"mine"_s }));
    }

    void editAddsAndDropsComponents() {
        installWithoutBackup();
        const auto revision = lib::loadState().appliedRev;

        const auto result = run(dots::Command::Edit, { .config = configFile(picks(u"a"_s, { u"two"_s }), false) });
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));
        QVERIFY(!QFile::exists(deployed(u"one"_s)));
        QVERIFY(QFile::exists(deployed(u"two"_s)));
        QVERIFY(QFile::exists(deployed(u"three"_s)));
        QCOMPARE(lib::loadState().appliedRev, revision);
    }

    void editKeepsVersion() {
        installWithoutBackup();
        commitOne("one v2");

        const auto result =
            run(dots::Command::Edit, { .config = configFile(picks(u"a"_s, { u"one"_s, u"two"_s }), false) });
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));
        QCOMPARE(bytes(deployed(u"one"_s)), QByteArray("one v1"));
        QVERIFY(QFile::exists(deployed(u"two"_s)));
        QCOMPARE(lib::loadState().appliedRev, m_firstRev);
    }

    void editRejectsSourceChange() {
        installWithoutBackup();
        const auto before = bytes(lib::configPath());

        const QJsonObject root{
            { u"version"_s, 1 },
            { u"source"_s, QJsonObject{ { u"url"_s, m_repo->remote }, { u"branch"_s, u"other"_s } } },
        };
        const auto file = m_env->at(u"other-source.json"_s);
        writeFile(file, QJsonDocument(root).toJson());

        verifyFailedWith(run(dots::Command::Edit, { .config = file }), u"cannot change the source"_s);
        QCOMPARE(bytes(lib::configPath()), before);
    }

    void editWarnsOnUnknownPick() {
        installWithoutBackup();

        const auto result = run(dots::Command::Edit, { .config = configFile(picks(u"a"_s, { u"nope"_s }), false) });
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));
        QVERIFY2(result.out.contains(u"Group a: unknown member nope"_s), qPrintable(result.out));
        QVERIFY(!QFile::exists(deployed(u"one"_s)));
    }

    void editRejectsTooFewPicks() {
        installWithoutBackup();
        const auto before = bytes(lib::configPath());

        const auto result = run(dots::Command::Edit, { .config = configFile(picks(u"b"_s, {}), false) });
        verifyFailedWith(result, u"Group b: needs at least 1 pick(s), got 0"_s);
        QCOMPARE(bytes(lib::configPath()), before);
    }

    void editFailsWhenInstalledRevisionMissing() {
        installWithoutBackup();
        auto state = lib::loadState();
        state.appliedRev = u"0123456789abcdef0123456789abcdef01234567"_s;
        lib::saveState(state);
        const auto before = bytes(lib::configPath());

        const auto result = run(dots::Command::Edit, { .config = configFile(picks(u"a"_s, { u"two"_s }), false) });
        verifyFailedWith(result, u"missing from the dots source"_s);
        QCOMPARE(bytes(lib::configPath()), before);
        QCOMPARE(lib::loadState(), state);
    }

    void updateMovesToLatest() {
        installWithoutBackup();
        commitOne("one v2");
        const auto latest = m_repo->commit(files("one v3"), u"latest"_s);

        const auto result = run(dots::Command::Update, {});
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));
        QCOMPARE(bytes(deployed(u"one"_s)), QByteArray("one v3"));
        QCOMPARE(lib::loadState().appliedRev, latest);
    }

    void updateUpgradesFlatpak() {
        installWithoutBackup();
        setupFakeFlatpak(R"([{"application_id":"org.example.App","version":"1.0","branch":"stable"}])",
            R"([{"application_id":"org.example.App","version":"2.0","branch":"stable"}])");

        const auto result = runUpdate();
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));
        QVERIFY2(result.out.contains(u"Flatpak updates (1)"_s), qPrintable(result.out));
        QVERIFY(result.out.contains(u"org.example.App 1.0 -> 2.0"_s));
        QVERIFY(result.out.contains(u"Upgrading Flatpak packages..."_s));
        const auto log = flatpakLog();
        QVERIFY(log.contains(u"flatpak list --json --system"_s));
        QVERIFY(log.contains(u"flatpak remote-ls --updates --json --system"_s));
        QVERIFY(log.contains(u"flatpak update --system -y"_s));
    }

    void updateCanSkipFlatpak() {
        installWithoutBackup();
        setupFakeFlatpak(R"([{"application_id":"org.example.App","version":"1.0","branch":"stable"}])",
            R"([{"application_id":"org.example.App","version":"2.0","branch":"stable"}])");

        const auto result = runUpdate(true);
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));
        QVERIFY(!result.out.contains(u"Flatpak"_s));
        QVERIFY(flatpakLog().isEmpty());
    }

    void updateWithoutFlatpakHidesIt() {
        installWithoutBackup();
        setupFakeFlatpak(R"([{"application_id":"org.example.App","version":"1.0","branch":"stable"}])",
            R"([{"application_id":"org.example.App","version":"2.0","branch":"stable"}])");
        QVERIFY(QFile::remove(m_env->at(u"bin/flatpak"_s)));

        const auto result = runUpdate();
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));
        QVERIFY(!result.out.contains(u"Flatpak"_s));
        QVERIFY(flatpakLog().isEmpty());
    }

    void updateNoUpgradeSkipsFlatpak() {
        installWithoutBackup();
        setupFakeFlatpak(R"([{"application_id":"org.example.App","version":"1.0","branch":"stable"}])",
            R"([{"application_id":"org.example.App","version":"2.0","branch":"stable"}])");

        const auto result = run(dots::Command::Update, {});
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));
        QVERIFY(!result.out.contains(u"Flatpak"_s));
        QVERIFY(flatpakLog().isEmpty());
    }

    void updateUpToDateIsQuiet() {
        installWithoutBackup();
        QCOMPARE(run(dots::Command::Update, {}).exit, 0);
        const auto before = bytes(lib::statePath());

        QCOMPARE(run(dots::Command::Update, {}).exit, 0);
        QCOMPARE(bytes(lib::statePath()), before);
    }

    void updateRecordsRevisionWithoutFileChanges() {
        installWithoutBackup();
        auto changed = files("one v1");
        changed.insert(u"unrelated.txt"_s, "x");
        const auto latest = m_repo->commit(changed, u"unrelated"_s);

        const auto result = run(dots::Command::Update, {});
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));
        QCOMPARE(lib::loadState().appliedRev, latest);
        const auto before = bytes(lib::statePath());

        QCOMPARE(run(dots::Command::Update, {}).exit, 0);
        QCOMPARE(bytes(lib::statePath()), before);
    }

    void failedBackupLeavesSetupUntouched() {
        writeFile(deployed(u"one"_s), "mine");
        QVERIFY(QFile::setPermissions(m_cwd->path(), QFile::ReadOwner | QFile::ExeOwner));
        QFile probe(QDir::current().filePath(u"probe"_s));
        if (probe.open(QIODevice::WriteOnly))
            QSKIP("permissions are not enforced");

        const auto result = run(dots::Command::Install, { .config = configFile({}) });
        QVERIFY(result.exit != 0);
        QCOMPARE(bytes(deployed(u"one"_s)), QByteArray("mine"));
        QVERIFY(!QFile::exists(lib::configPath()));
        QVERIFY(!QFile::exists(lib::statePath()));
    }

    void updateSwitchesBranch() {
        installWithoutBackup();
        std::ignore = m_repo->commit(files("one other"), u"other"_s, u"other"_s);

        const auto result = run(dots::Command::Update, { .branch = u"other"_s });
        QVERIFY2(result.exit == 0, qPrintable(result.err + result.out));
        const auto saved = lib::loadConfig();
        QVERIFY(saved.has_value());
        QCOMPARE(saved.value_or(lib::Config{}).source.branch, u"other"_s);
        QCOMPARE(bytes(deployed(u"one"_s)), QByteArray("one other"));
    }

    void failedEditLeavesLegacyStateUntouched() {
        const QJsonObject legacy{
            { u"applied_rev"_s, m_firstRev },
            { u"enabled_components"_s, QJsonArray{ u"one"_s, u"three"_s } },
        };
        writeFile(lib::statePath(), QJsonDocument(legacy).toJson());
        const QJsonObject cli{ { u"dots"_s, QJsonObject{ { u"url"_s, m_repo->remote }, { u"branch"_s, u"main"_s } } } };
        writeFile(caelestia::config::Config::configDir() + u"/cli.json"_s, QJsonDocument(cli).toJson());
        const auto before = bytes(lib::statePath());

        const auto result = run(dots::Command::Edit, { .config = configFile(picks(u"b"_s, {}), false) });
        verifyFailedWith(result, u"needs at least 1 pick(s)"_s);
        QCOMPARE(bytes(lib::statePath()), before);
        QVERIFY(!QFile::exists(lib::configPath()));
    }
};

} // namespace

QTEST_GUILESS_MAIN(TestDots)

#include "dots_test.moc"
