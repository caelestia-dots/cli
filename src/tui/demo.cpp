#include "tui/demo.hpp"

#include <qdir.h>
#include <qfile.h>
#include <qtemporarydir.h>
#include <qtextstream.h>

#include "tui/flow.hpp"
#include "tui/greeting.hpp"

namespace caelestia::cli::tui {

using Qt::StringLiterals::operator""_s;

namespace {

constexpr auto k_manifest = R"(
version = 1

[[groups]]
name = "aur_helper"
label = "AUR helper"
default = ["paru"]
min = 1
max = 1
[[groups.members]]
name = "paru"
[[groups.members]]
name = "yay"

[[groups]]
name = "browser"
label = "Browser"
default = ["firefox"]
min = 1
max = 2
app = "browser"
[[groups.members]]
name = "firefox"
exec = ["firefox"]
[[groups.members]]
name = "zen"
exec = ["zen-browser"]
[[groups.members]]
name = "chromium"
exec = ["chromium"]
)";

// files that exist show as modified
ReviewInput demoReview(const QString& existingDir) {
    ReviewInput input;
    input.plan.newlyEnabled = { u"paru"_s, u"firefox"_s };
    input.plan.dropped = { u"chromium"_s };
    input.subjects = { u"feat: add zen browser"_s, u"fix: correct fish prompt"_s };
    input.plan.aurHelpersToInstall = { u"paru"_s };
    input.plan.packagesToInstall = { u"paru"_s, u"firefox"_s };
    input.plan.packagesToRemove = { u"old-pkg"_s, u"older-pkg"_s };
    input.plan.removedPackages[u"old-pkg"_s] = {
        { .name = u"old-pkg"_s, .dependents = { .required = { u"some-app"_s, u"other-app"_s }, .optional = {} } },
    };
    input.plan.removedPackages[u"older-pkg"_s] = {
        { .name = u"older-pkg"_s, .dependents = { .required = {}, .optional = { u"a"_s, u"b"_s } } },
    };
    for (int i = 0; i < 30; i++)
        input.plan.place << dots::FileChange{ .repoPath = u"f"_s, .dest = u"/home/user/.config/file%1"_s.arg(i) };
    for (int i = 0; i < 5; i++) {
        const auto dest = u"%1/changed%2"_s.arg(existingDir).arg(i);
        if (QFile file(dest); file.open(QFile::WriteOnly))
            input.plan.place << dots::FileChange{ .repoPath = u"f"_s, .dest = dest };
    }
    for (int i = 0; i < 5; i++)
        input.plan.deletes << u"/home/user/.config/gone%1"_s.arg(i);
    input.plan.conflicts = {
        { .repoPath = u"f"_s, .dest = u"/home/user/.config/edited0"_s },
        { .repoPath = u"f"_s, .dest = u"/home/user/.config/edited1"_s },
    };
    const packages::Package bash{ .name = u"bash"_s, .version = u"5.2"_s, .source = u"core"_s };
    input.systemUpdates = { { .package = bash, .newVersion = u"5.3"_s } };
    input.warnings = { u"package steps skipped: no package backend"_s };
    input.backupFiles = { QDir::tempPath() };
    return input;
}

int demo(const parser::NoArgs& /*args*/, const parser::Context& /*context*/) {
    const auto manifest = dots::parseManifest(QString::fromUtf8(k_manifest));
    dots::Config config;
    config.groups[u"aur_helper"_s] = { u"paru"_s };
    config.groups[u"browser"_s] = { u"firefox"_s, u"zen"_s };
    const QTemporaryDir existing;
    auto greeting = installGreeting();
    greeting.first() += u" (demo)"_s;

    const auto result = runFlow({
        .title = u"Caelestia demo"_s,
        .confirmLabel = u"Install"_s,
        .manifest = &manifest,
        .config = config,
        .newMembers = { { u"browser"_s, { u"zen"_s } } },
        .start = FlowOptions::Start::Configure,
        .splash = true,
        .greeting = greeting,
        .review =
            [&existing](const dots::Config& /*config*/, const QHash<QString, QStringList>& chosenApps) {
                auto input = demoReview(existing.path());
                input.appChanges = chosenApps;
                return input;
            },
    });

    QTextStream out(stdout);
    if (!result) {
        out << "aborted\n";
        return 0;
    }
    out << "confirmed, keep: " << result->choices.packagesToKeep.join(u", "_s)
        << ", overwrite: " << result->choices.conflictsToOverwrite.join(u", "_s)
        << ", backup: " << result->choices.backup << "\n";
    return 0;
}

} // namespace

parser::NodePtr demoNode() {
    return parser::leaf<parser::NoArgs>({
        .name = u"tui-demo"_s,
        .help = u"try the install/update terminal UI with fixed data"_s,
        .run = demo,
    });
}

} // namespace caelestia::cli::tui
