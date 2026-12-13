#include "tui/demo.hpp"

#include <qtextstream.h>

#include "tui/flow.hpp"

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
[[groups.members]]
name = "firefox"
[[groups.members]]
name = "zen"
[[groups.members]]
name = "chromium"
)";

ReviewInput demoReview(const dots::Config& /*config*/) {
    ReviewInput input;
    input.plan.enabled = { u"paru"_s, u"firefox"_s };
    input.plan.packagesToInstall = { u"paru"_s, u"firefox"_s };
    input.plan.packagesToRemove = { u"old-pkg"_s, u"older-pkg"_s };
    for (int i = 0; i < 40; i++)
        input.plan.place << dots::FileChange{ .repoPath = u"f"_s, .dest = u"/home/user/.config/file%1"_s.arg(i) };
    input.offerBackup = true;
    input.offerLegacyClear = true;
    return input;
}

int demo(const parser::NoArgs& /*args*/, const parser::Context& /*context*/) {
    const auto manifest = dots::parseManifest(QString::fromUtf8(k_manifest));
    dots::Config config;
    config.groups[u"aur_helper"_s] = { u"paru"_s };
    config.groups[u"browser"_s] = { u"firefox"_s };

    const auto result = runFlow({
        .title = u"Caelestia demo"_s,
        .confirmLabel = u"Install"_s,
        .manifest = &manifest,
        .config = config,
        .newMembers = { { u"browser"_s, { u"zen"_s } } },
        .start = FlowOptions::Start::Configure,
        .review = demoReview,
    });

    QTextStream out(stdout);
    if (!result) {
        out << "aborted\n";
        return 0;
    }
    out << "confirmed, remove: " << result->choices.packagesToRemove.join(u", "_s)
        << ", backup: " << result->choices.backup << ", clear legacy: " << result->choices.clearLegacy << "\n";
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
