#include <qtest.h>

#include <caelestia/dots/config.hpp>
#include <caelestia/dots/manifest.hpp>

#include "tui/configuremodel.hpp"

using caelestia::cli::tui::ConfigureModel;
using caelestia::dots::Config;
using caelestia::dots::Manifest;
using Qt::StringLiterals::operator""_s;

namespace {

constexpr auto k_manifest = R"(
version = 1

[[groups]]
name = "aur_helper"
default = ["paru"]
min = 1
max = 1
[[groups.members]]
name = "paru"
[[groups.members]]
name = "yay"

[[groups]]
name = "browser"
default = ["firefox"]
min = 1
max = 2
[[groups.members]]
name = "firefox"
[[groups.members]]
name = "zen"
[[groups.members]]
name = "chromium"

[[groups]]
name = "extras"
[[groups.members]]
name = "a"
[[groups.members]]
name = "b"
)";

constexpr auto k_appManifest = R"(
version = 1

[[groups]]
name = "editor"
app = "editor"
[[groups.members]]
name = "micro"
exec = ["micro"]
[[groups.members]]
name = "nvim"
exec = ["foot", "nvim"]
[[groups.members]]
name = "zed"
exec = ["zeditor"]
[[groups.members]]
name = "notes"

[[groups]]
name = "tools"
[[groups.members]]
name = "a"
exec = ["a"]
[[groups.members]]
name = "b"
exec = ["b"]
)";

class ConfigureModelTest : public QObject {
    Q_OBJECT

private:
    Manifest m_manifest = caelestia::dots::parseManifest(QString::fromUtf8(k_manifest));

    Manifest m_appManifest = caelestia::dots::parseManifest(QString::fromUtf8(k_appManifest));

    [[nodiscard]] static Config picks(const QSet<QString>& editor) {
        Config config;
        config.groups[u"editor"_s] = editor;
        config.groups[u"tools"_s] = { u"a"_s, u"b"_s };
        return config;
    }

    [[nodiscard]] Config initial() const {
        Config config;
        config.groups[u"aur_helper"_s] = { u"paru"_s };
        config.groups[u"browser"_s] = { u"firefox"_s };
        return config;
    }

private slots:

    void initialPicksComeFromConfig() {
        const ConfigureModel model(m_manifest, initial());
        QCOMPARE(model.groups().size(), 3);
        QVERIFY(model.picked(u"aur_helper"_s, u"paru"_s));
        QVERIFY(!model.picked(u"aur_helper"_s, u"yay"_s));
        QVERIFY(!model.picked(u"extras"_s, u"a"_s));
        QVERIFY(model.picked(u"browser"_s, u"firefox"_s));
        QVERIFY(model.single(model.groups().at(0)));
        QVERIFY(!model.single(model.groups().at(1)));
        QVERIFY(model.problems().isEmpty());
    }

    void limitsDescribeMinAndMax_data() {
        QTest::addColumn<int>("min");
        QTest::addColumn<int>("max");
        QTest::addColumn<QString>("text");
        QTest::newRow("none") << 0 << 0 << u""_s;
        QTest::newRow("exactly") << 2 << 2 << u"Pick exactly 2"_s;
        QTest::newRow("at least") << 1 << 0 << u"Pick at least 1"_s;
        QTest::newRow("up to") << 0 << 3 << u"Pick up to 3"_s;
        QTest::newRow("range") << 1 << 3 << u"Pick 1 to 3"_s;
    }

    void limitsDescribeMinAndMax() {
        QFETCH(const int, min);
        QFETCH(const int, max);
        QFETCH(const QString, text);
        QCOMPARE(ConfigureModel::limits({ .min = min, .max = max }), text);
    }

    void singleGroupReplacesPick() {
        ConfigureModel model(m_manifest, initial());
        QVERIFY(model.toggle(u"aur_helper"_s, u"yay"_s));
        QVERIFY(model.picked(u"aur_helper"_s, u"yay"_s));
        QVERIFY(!model.picked(u"aur_helper"_s, u"paru"_s));
        QVERIFY(model.problems().isEmpty());
    }

    void singleGroupWithMinCannotBeEmptied() {
        ConfigureModel model(m_manifest, initial());
        QVERIFY(!model.toggle(u"aur_helper"_s, u"paru"_s));
        QVERIFY(model.picked(u"aur_helper"_s, u"paru"_s));
    }

    void multiGroupToggles() {
        ConfigureModel model(m_manifest, initial());
        QVERIFY(model.toggle(u"extras"_s, u"a"_s));
        QVERIFY(model.toggle(u"extras"_s, u"b"_s));
        QVERIFY(model.picked(u"extras"_s, u"a"_s));
        QVERIFY(model.picked(u"extras"_s, u"b"_s));
        QVERIFY(model.toggle(u"extras"_s, u"a"_s));
        QVERIFY(!model.picked(u"extras"_s, u"a"_s));
        QVERIFY(!model.toggle(u"extras"_s, u"missing"_s));
    }

    void maxIsEnforced() {
        ConfigureModel model(m_manifest, initial());
        QVERIFY(model.toggle(u"browser"_s, u"zen"_s));
        QVERIFY(!model.toggle(u"browser"_s, u"chromium"_s));
        QVERIFY(!model.picked(u"browser"_s, u"chromium"_s));
        QVERIFY(model.problems().isEmpty());
    }

    void belowMinIsAProblem() {
        ConfigureModel model(m_manifest, initial());
        QVERIFY(model.toggle(u"browser"_s, u"firefox"_s));
        const auto problems = model.problems();
        QCOMPARE(problems.size(), 1);
        QVERIFY(problems.first().contains(u"browser"_s));
    }

    void newMembersAreFlagged() {
        const ConfigureModel model(m_manifest, initial(), { { u"browser"_s, { u"zen"_s } } });
        QVERIFY(model.isNew(u"browser"_s, u"zen"_s));
        QVERIFY(!model.isNew(u"browser"_s, u"firefox"_s));
        QVERIFY(!model.isNew(u"extras"_s, u"zen"_s));
    }

    void defaultPreselectsTheSetMember() {
        const ConfigureModel model(
            m_appManifest, picks({ u"micro"_s, u"nvim"_s }), {}, { { u"editor"_s, { u"foot"_s, u"nvim"_s } } });
        QCOMPARE(model.defaultMember(u"editor"_s), u"nvim"_s);
        QVERIFY(model.chosenApps().isEmpty());
    }

    void defaultFallsBackToFirstPickedExec() {
        const QSet<QString> editor{ u"zed"_s, u"nvim"_s, u"notes"_s };
        const ConfigureModel unset(m_appManifest, picks(editor));
        QCOMPARE(unset.defaultMember(u"editor"_s), u"nvim"_s);

        const ConfigureModel unmanaged(m_appManifest, picks(editor), {}, { { u"editor"_s, { u"vim"_s } } });
        QCOMPARE(unmanaged.defaultMember(u"editor"_s), u"nvim"_s);
        QVERIFY(unmanaged.chosenApps().isEmpty());
    }

    void defaultMovesWhenUnpicked() {
        ConfigureModel model(
            m_appManifest, picks({ u"micro"_s, u"nvim"_s, u"zed"_s }), {}, { { u"editor"_s, { u"zeditor"_s } } });
        QCOMPARE(model.defaultMember(u"editor"_s), u"zed"_s);
        QVERIFY(model.toggle(u"editor"_s, u"zed"_s));
        QCOMPARE(model.defaultMember(u"editor"_s), u"micro"_s);

        QVERIFY(model.toggle(u"editor"_s, u"micro"_s));
        QVERIFY(model.defaultMember(u"editor"_s).isEmpty());
        QVERIFY(model.toggle(u"editor"_s, u"micro"_s));
        QCOMPARE(model.defaultMember(u"editor"_s), u"nvim"_s);
    }

    void defaultAbsentWithoutChoice() {
        ConfigureModel model(m_appManifest, picks({ u"micro"_s, u"notes"_s }));
        QVERIFY(model.defaultMember(u"editor"_s).isEmpty());
        QVERIFY(model.defaultMember(u"tools"_s).isEmpty());
        QVERIFY(model.defaultMember(u"missing"_s).isEmpty());
        QVERIFY(!model.setDefault(u"tools"_s, u"a"_s));
        QVERIFY(!model.setDefault(u"editor"_s, u"micro"_s));

        QVERIFY(model.toggle(u"editor"_s, u"micro"_s));
        QVERIFY(model.defaultMember(u"editor"_s).isEmpty());
    }

    void setDefaultRefusesMembersThatCannotBeDefault() {
        ConfigureModel model(m_appManifest, picks({ u"micro"_s, u"nvim"_s, u"notes"_s }));
        QVERIFY(!model.setDefault(u"editor"_s, u"notes"_s));
        QVERIFY(!model.setDefault(u"editor"_s, u"zed"_s));
        QVERIFY(!model.setDefault(u"editor"_s, u"missing"_s));
        QVERIFY(model.chosenApps().isEmpty());
    }

    void chosenDefaultIsReported() {
        ConfigureModel model(m_appManifest, picks({ u"micro"_s, u"nvim"_s }), {}, { { u"editor"_s, { u"vim"_s } } });
        QVERIFY(model.setDefault(u"editor"_s, u"nvim"_s));
        QCOMPARE(model.defaultMember(u"editor"_s), u"nvim"_s);
        QCOMPARE(model.chosenApps(), (QHash<QString, QStringList>{ { u"editor"_s, { u"foot"_s, u"nvim"_s } } }));
    }

    void chosenDefaultFollowsTheMarker() {
        ConfigureModel model(m_appManifest, picks({ u"micro"_s, u"nvim"_s, u"zed"_s }));
        QVERIFY(model.setDefault(u"editor"_s, u"zed"_s));
        QVERIFY(model.toggle(u"editor"_s, u"zed"_s));
        QCOMPARE(model.chosenApps(), (QHash<QString, QStringList>{ { u"editor"_s, { u"micro"_s } } }));

        QVERIFY(model.toggle(u"editor"_s, u"nvim"_s));
        QVERIFY(model.chosenApps().isEmpty());
    }
};

} // namespace

QTEST_APPLESS_MAIN(ConfigureModelTest)

#include "configuremodel_test.moc"
