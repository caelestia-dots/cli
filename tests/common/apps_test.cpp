#include <qjsonarray.h>
#include <qtest.h>

#include <caelestia/config/config.hpp>

#include "common/apps.hpp"
#include "common.hpp"

using namespace caelestia::cli::test;
namespace common = caelestia::cli::common;
namespace config = caelestia::config;
using Apps = QHash<QString, QStringList>;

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

    void appArgvsReadsConfiguredValues() {
        setApps(R"({"apps":{"browser":"zen-browser","editor":["foot","nvim"]}})");
        QCOMPARE(common::appArgvs({ u"browser"_s, u"editor"_s }),
            (Apps{ { u"browser"_s, { u"zen-browser"_s } }, { u"editor"_s, { u"foot"_s, u"nvim"_s } } }));
    }

    void appArgvsUseBuiltInDefaultWhenUnset() {
        setApps("{}");
        QCOMPARE(common::appArgvs({ u"browser"_s }), (Apps{ { u"browser"_s, config::ConfigApps::defaultBrowser() } }));
    }

    void appArgvsSkipUnknownKeys() {
        setApps("{}");
        QVERIFY(common::appArgvs({ u"chat"_s }).isEmpty());
    }

    void writeStoresArraysAndKeepsOtherKeys() {
        setApps(R"({"apps":{"files":"thunar","browser":"firefox"},"other":1})");
        common::writeApps({ { u"browser"_s, { u"zen-browser"_s } }, { u"editor"_s, { u"foot"_s, u"nvim"_s } } });
        config::Config::instance().reload();

        const auto& settings = config::Config::instance();
        QCOMPARE(settings.value(u"apps.browser"_s), QJsonValue(QJsonArray{ u"zen-browser"_s }));
        QCOMPARE(settings.value(u"apps.editor"_s), QJsonValue(QJsonArray{ u"foot"_s, u"nvim"_s }));
        QCOMPARE(settings.value(u"apps.files"_s), QJsonValue(u"thunar"_s));
        QCOMPARE(settings.value(u"other"_s), QJsonValue(1));
    }
};

} // namespace

QTEST_GUILESS_MAIN(TestApps)

#include "apps_test.moc"
