#include <qtest.h>

#include <caelestia/dots/config.hpp>
#include <caelestia/dots/manifest.hpp>

#include "common/dots.hpp"
#include "common.hpp"

using namespace caelestia::cli::test;
namespace common = caelestia::cli::common;
using caelestia::dots::Config;
using Apps = QHash<QString, QStringList>;

namespace {

constexpr auto k_manifest = R"(
version = 1

[[groups]]
name = "browser"
app = "browser"
[[groups.members]]
name = "firefox"
exec = ["firefox"]
[[groups.members]]
name = "zen"
exec = ["zen-browser"]

[[groups]]
name = "editor"
app = "editor"
[[groups.members]]
name = "micro"
exec = ["micro"]
[[groups.members]]
name = "nvim"
exec = ["foot", "nvim"]

[[groups]]
name = "extras"
[[groups.members]]
name = "a"
exec = ["a"]
)";

class TestDots : public QObject, protected Sandbox {
    Q_OBJECT

private:
    caelestia::dots::Manifest m_manifest = caelestia::dots::parseManifest(QString::fromUtf8(k_manifest));

    [[nodiscard]] static Config picks() {
        Config config;
        config.groups[u"browser"_s] = { u"firefox"_s, u"zen"_s };
        config.groups[u"editor"_s] = { u"micro"_s };
        return config;
    }

private slots:

    void initTestCase() { setupEnvironment(); }

    void appKeysComeFromGroupsWithApp() {
        QCOMPARE(common::appKeys(m_manifest), (QStringList{ u"browser"_s, u"editor"_s }));
    }

    void changesFillUnsetKeys() {
        QCOMPARE(common::appChanges(m_manifest, picks(), {}),
            (Apps{ { u"browser"_s, { u"firefox"_s } }, { u"editor"_s, { u"micro"_s } } }));
    }

    void changesLeaveUnmanagedAndPickedValuesAlone() {
        const Apps current{ { u"browser"_s, { u"vim"_s } }, { u"editor"_s, { u"micro"_s } } };
        QVERIFY(common::appChanges(m_manifest, picks(), current).isEmpty());
    }

    void explicitChoiceBeatsDefault() {
        const Apps chosen{ { u"browser"_s, { u"zen-browser"_s } } };
        QCOMPARE(common::appChanges(m_manifest, picks(), {}, chosen),
            (Apps{ { u"browser"_s, { u"zen-browser"_s } }, { u"editor"_s, { u"micro"_s } } }));
    }

    void explicitChoiceOverridesUnmanagedValue() {
        const Apps current{ { u"browser"_s, { u"vim"_s } }, { u"editor"_s, { u"micro"_s } } };
        const Apps chosen{ { u"browser"_s, { u"zen-browser"_s } } };
        QCOMPARE(common::appChanges(m_manifest, picks(), current, chosen), chosen);
    }

    void unchangedChoiceIsNotWritten() {
        const Apps current{ { u"browser"_s, { u"zen-browser"_s } }, { u"editor"_s, { u"micro"_s } } };
        QVERIFY(common::appChanges(m_manifest, picks(), current, current).isEmpty());
    }
};

} // namespace

QTEST_GUILESS_MAIN(TestDots)

#include "dots_test.moc"
