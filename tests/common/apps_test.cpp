#include <qtest.h>

#include <caelestia/config/config.hpp>

#include "common/apps.hpp"
#include "common.hpp"

using namespace caelestia::cli::test;
namespace common = caelestia::cli::common;
namespace config = caelestia::config;

namespace {

class TestApps : public QObject, protected Sandbox {
    Q_OBJECT

private:
    static void setApps(const QByteArray& json) {
        writeFile(config::Config::configPath(), json);
        config::Config::instance().reload();
    }

private slots:

    void initTestCase() { setupEnvironment(); }

    void appArgvReadsConfiguredValues() {
        setApps(R"({"apps":{"browser":"zen-browser","editor":["foot","nvim"]}})");
        QCOMPARE(common::appArgv(u"browser"_s), (QStringList{ u"zen-browser"_s }));
        QCOMPARE(common::appArgv(u"editor"_s), (QStringList{ u"foot"_s, u"nvim"_s }));
    }

    void appArgvUsesBuiltInDefaultWhenUnset() {
        setApps("{}");
        QCOMPARE(common::appArgv(u"browser"_s), config::ConfigApps::defaultBrowser());
    }

    void appArgvIsEmptyForUnknownName() {
        setApps("{}");
        QVERIFY(common::appArgv(u"chat"_s).isEmpty());
    }
};

} // namespace

QTEST_GUILESS_MAIN(TestApps)

#include "apps_test.moc"
