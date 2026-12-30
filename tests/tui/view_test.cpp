#include <qdir.h>
#include <qtest.h>

#include <caelestia/dots/config.hpp>
#include <caelestia/dots/manifest.hpp>
#include <ftxui/component/component.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/screen/screen.hpp>
#include <ftxui/screen/terminal.hpp>

#include <utility>

#include "tui/configuremodel.hpp"
#include "tui/configureview.hpp"
#include "tui/reviewmodel.hpp"
#include "tui/reviewview.hpp"
#include "tui/theme.hpp"

using caelestia::cli::tui::ConfigureModel;
using caelestia::cli::tui::configureView;
using caelestia::cli::tui::ReviewInput;
using caelestia::cli::tui::ReviewModel;
using caelestia::cli::tui::reviewView;
using caelestia::cli::tui::Theme;
using caelestia::cli::tui::themeFor;
using caelestia::dots::Config;
using ftxui::Event;
namespace packages = caelestia::packages;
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
)";

class ViewTest : public QObject {
    Q_OBJECT

private:
    caelestia::dots::Manifest m_manifest = caelestia::dots::parseManifest(QString::fromUtf8(k_manifest));
    Theme m_theme = themeFor(u"linux");

    [[nodiscard]] static Config initial() {
        Config config;
        config.groups[u"aur_helper"_s] = { u"paru"_s };
        config.groups[u"browser"_s] = { u"firefox"_s };
        return config;
    }

    [[nodiscard]] static QStringList render(const ftxui::Component& component) {
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(80), ftxui::Dimension::Fixed(25));
        ftxui::Render(screen, component->Render());
        QStringList lines;
        for (int y = 0; y < screen.dimy(); y++) {
            QString line;
            for (int x = 0; x < screen.dimx(); x++)
                line += QString::fromStdString(screen.PixelAt(x, y).character).leftJustified(1);
            lines << line;
        }
        return lines;
    }

    [[nodiscard]] static bool shows(const ftxui::Component& component, const QString& text) {
        return render(component).join(u'\n').contains(text);
    }

    static void press(const ftxui::Component& component, const Event& event, int times = 1) {
        for (int i = 0; i < times; i++)
            QVERIFY(component->OnEvent(event));
    }

    static void mouse(const ftxui::Component& component, ftxui::Mouse::Button button, QPoint at) {
        component->OnEvent(Event::Mouse("", ftxui::Mouse{ .button = button, .x = at.x(), .y = at.y() }));
    }

    static void click(const ftxui::Component& component, const QString& text, int times = 1) {
        const auto at = locate(component, text);
        QVERIFY2(at.y() >= 0, qPrintable(text));
        for (int i = 0; i < times; i++)
            mouse(component, ftxui::Mouse::Left, at);
    }

    [[nodiscard]] static QPoint locate(const ftxui::Component& component, const QString& text) {
        const auto lines = render(component);
        for (qsizetype y = 0; y < lines.size(); y++) {
            if (const auto x = lines.at(y).indexOf(text); x >= 0)
                return { static_cast<int>(x), static_cast<int>(y) };
        }
        return { -1, -1 };
    }

    [[nodiscard]] static ReviewInput longReview() {
        ReviewInput input;
        for (int i = 0; i < 60; i++)
            input.plan.place << caelestia::dots::FileChange{ .repoPath = u"f"_s, .dest = u"/home/u/file%1"_s.arg(i) };
        return input;
    }

    [[nodiscard]] static ReviewInput sample() {
        ReviewInput input;
        input.plan.newlyEnabled = { u"shell"_s };
        input.plan.packagesToInstall = { u"foot"_s, u"fish"_s };
        input.plan.packagesToRemove = { u"old"_s, u"older"_s };
        input.plan.place = { { .repoPath = u"f"_s, .dest = QDir::tempPath() } };
        input.backupFiles = { QDir::tempPath() };
        return input;
    }

    static void checkConsoleGlyphs(const ftxui::Component& component) {
        constexpr std::u32string_view k_allowed = U"─│┌┐└┘├┤┬┴┼";
        const auto lines = render(component);
        for (const auto& line : lines) {
            const auto glyphs = line.toUcs4();
            for (const auto cp : glyphs)
                QVERIFY2(cp < 0x80 || k_allowed.find(static_cast<char32_t>(cp)) != std::u32string_view::npos,
                    qPrintable(QString::number(cp, 16)));
        }
    }

private slots:

    void configureShowsGroupsAndPicks() {
        ConfigureModel model(m_manifest, initial());
        const auto view = configureView(model, m_theme, { .title = u"Caelestia install"_s });

        QVERIFY(shows(view, u"Caelestia install"_s));
        QVERIFY(shows(view, u"Components > Review"_s));
        for (const auto* text : { "aur_helper", "browser", "Review", "Abort", "q abort" })
            QVERIFY2(shows(view, QString::fromLatin1(text)), text);

        press(view, Event::Return);
        QVERIFY(shows(view, u"(*) paru"_s));
        QVERIFY(shows(view, u"( ) yay"_s));
        QVERIFY(!shows(view, u"picked"_s));

        press(view, Event::Escape);
        press(view, Event::ArrowDown);
        press(view, Event::ArrowRight);
        QVERIFY(shows(view, u"[x] firefox"_s));
        QVERIFY(shows(view, u"[ ] zen"_s));
    }

    void onlyInactiveBordersAreDimmed() {
        ConfigureModel model(m_manifest, initial());
        const auto view = configureView(model, m_theme, { .title = u"Caelestia install"_s });
        auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(80), ftxui::Dimension::Fixed(25));
        ftxui::Render(screen, view->Render());

        QVERIFY(!screen.PixelAt(0, 1).dim);
        QVERIFY(screen.PixelAt(26, 1).dim);
        QVERIFY(screen.PixelAt(0, 20).dim);
        QVERIFY(!screen.PixelAt(28, 1).dim);
        QVERIFY(!screen.PixelAt(2, 2).dim);
        QVERIFY(!screen.PixelAt(30, 3).dim);
    }

    void configurePanesHaveOwnBorders() {
        ConfigureModel model(m_manifest, initial());
        const auto lines = render(configureView(model, m_theme, {}));
        QVERIFY(lines.at(1).startsWith(u"┌─[1]─Groups─"_s));
        QCOMPARE(lines.at(1).mid(25, 18), u"┐┌─[2]─aur_helper─"_s);
        QCOMPARE(lines.at(19).left(27), u"└"_s + u"─"_s.repeated(24) + u"┘│"_s);
        QVERIFY(lines.at(20).startsWith(u"┌─[3]─Actions─"_s));
        QCOMPARE(lines.at(23).mid(25, 2), u"┘└"_s);
        QVERIFY(lines.at(23).endsWith(u'┘'));
    }

    void configureJumpKeysFocusPanes() {
        ConfigureModel model(m_manifest, initial());
        const auto view = configureView(model, m_theme, {});

        press(view, Event::ArrowDown);
        press(view, Event::Character('2'));
        QVERIFY(shows(view, u">[x] firefox"_s));
        press(view, Event::Character('3'));
        QVERIFY(shows(view, u">Review"_s));
        QVERIFY(shows(view, u"[x] firefox"_s));
        press(view, Event::Character('1'));
        QVERIFY(shows(view, u">browser"_s));
    }

    void configureShowsGroupLimits() {
        const auto manifest = caelestia::dots::parseManifest(QString::fromUtf8(R"(
version = 1

[[groups]]
name = "extras"
[[groups.members]]
name = "a"

[[groups]]
name = "A very long group name with spaces"
min = 1
max = 2
[[groups.members]]
name = "b"
)"));
        ConfigureModel model(manifest, {});
        const auto view = configureView(model, m_theme, {});

        auto lines = render(view);
        QVERIFY(!shows(view, u"Pick"_s));
        QVERIFY(lines.at(2).contains(u" 0/1 │"_s));
        QVERIFY(lines.at(2).endsWith(u" 0 picked │"_s));
        QCOMPARE(lines.at(3).mid(27, 6), u" [ ] a"_s);

        press(view, Event::ArrowDown);
        lines = render(view);
        QVERIFY(lines.at(2).contains(u"│ Pick 1 to 2"_s));
        QVERIFY(lines.at(2).endsWith(u" 0 of 1 picked, pick 1 more │"_s));
        QVERIFY(lines.at(3).contains(u"[ ] b"_s));
        QVERIFY(lines.at(3).startsWith(u"│>A very long group"_s));
        QVERIFY(lines.at(3).contains(u" 0/1 ││"_s));
        QVERIFY(lines.at(3).endsWith(u'│'));
    }

    void configureShowsGroupLabels() {
        const auto manifest = caelestia::dots::parseManifest(QString::fromUtf8(R"(
version = 1

[[groups]]
name = "bar_style"
label = "Bar style"
[[groups.members]]
name = "paru"

[[groups]]
name = "browser"
[[groups.members]]
name = "zen"
)"));
        ConfigureModel model(manifest, {});
        const auto view = configureView(model, m_theme, {});

        QVERIFY(shows(view, u"Bar style"_s));
        QVERIFY(!shows(view, u"bar_style"_s));
        QVERIFY(shows(view, u"browser"_s));

        press(view, Event::Return);
        press(view, Event::Character(' '));
        QVERIFY(model.picked(u"bar_style"_s, u"paru"_s));
    }

    void configureMarksNewMembers() {
        ConfigureModel model(m_manifest, initial(), { { u"browser"_s, { u"zen"_s } } });
        const auto view = configureView(model, m_theme, {});
        press(view, Event::ArrowDown);
        press(view, Event::Return);
        QVERIFY(shows(view, u"[ ] zen (new)"_s));
        QVERIFY(!shows(view, u"firefox (new)"_s));
    }

    void configureNavigationAndToggles() {
        ConfigureModel model(m_manifest, initial());
        const auto view = configureView(model, m_theme, {});

        QVERIFY(!view->OnEvent(Event::Character(' ')));

        press(view, Event::ArrowDown);
        press(view, Event::Return);
        press(view, Event::ArrowDown);
        press(view, Event::Character(' '));
        QVERIFY(model.picked(u"browser"_s, u"zen"_s));

        press(view, Event::Escape);
        QVERIFY(!view->OnEvent(Event::Character(' ')));
        QVERIFY(model.picked(u"browser"_s, u"zen"_s));
        press(view, Event::Return);
        press(view, Event::ArrowDown);
        press(view, Event::Character(' '));
        QVERIFY(!model.picked(u"browser"_s, u"zen"_s));
    }

    void configureArrowsStayInPaneOrCycle() {
        ConfigureModel model(m_manifest, initial());
        const auto view = configureView(model, m_theme, {});

        press(view, Event::ArrowDown, 5);
        QVERIFY(shows(view, u">browser"_s));
        press(view, Event::ArrowUp, 5);
        QVERIFY(shows(view, u">aur_helper"_s));

        press(view, Event::ArrowRight);
        QVERIFY(shows(view, u">(*) paru"_s));
        press(view, Event::ArrowRight);
        QVERIFY(shows(view, u">Review"_s));
        press(view, Event::ArrowUp);
        QVERIFY(shows(view, u">Review"_s));
        press(view, Event::ArrowDown, 5);
        QVERIFY(shows(view, u">Abort"_s));

        press(view, Event::ArrowRight);
        QVERIFY(shows(view, u">aur_helper"_s));
        press(view, Event::ArrowLeft, 2);
        QVERIFY(shows(view, u">(*) paru"_s));
    }

    void configureSkipsUnpickedWhenGroupIsFull() {
        const auto manifest = caelestia::dots::parseManifest(QString::fromUtf8(R"(
version = 1

[[groups]]
name = "extras"
max = 2
[[groups.members]]
name = "a"
[[groups.members]]
name = "b"
[[groups.members]]
name = "c"
)"));
        Config config;
        config.groups[u"extras"_s] = { u"b"_s, u"c"_s };
        ConfigureModel model(manifest, config);
        const auto view = configureView(model, m_theme, {});

        press(view, Event::Return);
        QVERIFY(shows(view, u">[x] b"_s));
        QVERIFY(shows(view, u"2 of 2 picked, full"_s));
        press(view, Event::ArrowUp);
        QVERIFY(shows(view, u">[x] b"_s));
        press(view, Event::ArrowDown, 2);
        QVERIFY(shows(view, u">[x] c"_s));

        press(view, Event::Character(' '));
        QVERIFY(shows(view, u"1 of 2 picked "_s));
        press(view, Event::ArrowUp, 2);
        press(view, Event::Character(' '));
        QVERIFY(model.picked(u"extras"_s, u"a"_s));
        QVERIFY(!model.picked(u"extras"_s, u"c"_s));
        press(view, Event::ArrowDown, 2);
        QVERIFY(shows(view, u">[x] b"_s));
    }

    void configureMarksTheDefaultApp() {
        const auto manifest = caelestia::dots::parseManifest(QString::fromUtf8(R"(
version = 1
[[groups]]
name = "editor"
app = "editor"
[[groups.members]]
name = "micro"
exec = ["micro"]
[[groups.members]]
name = "nvim"
exec = ["nvim"]
)"));
        Config config;
        config.groups[u"editor"_s] = { u"micro"_s };
        ConfigureModel model(manifest, config);
        const auto view = configureView(model, m_theme, {});

        press(view, Event::Return);
        QVERIFY(!shows(view, u"(default)"_s));
        QVERIFY(!shows(view, u"d default"_s));
        press(view, Event::ArrowDown);
        press(view, Event::Character(' '));
        QVERIFY(shows(view, u"d default"_s));
        QVERIFY(shows(view, u"micro (default)"_s));
        QVERIFY(!shows(view, u"nvim (default)"_s));

        press(view, Event::Character('d'));
        QVERIFY(shows(view, u"nvim (default)"_s));
        QVERIFY(!shows(view, u"micro (default)"_s));
        QCOMPARE(model.chosenApps(), (QHash<QString, QStringList>{ { u"editor"_s, { u"nvim"_s } } }));
    }

    void configureAbortsFromPane() {
        ConfigureModel model(m_manifest, initial());
        int aborts = 0;
        const auto view = configureView(model, m_theme,
            {
                .abort =
                    [&] {
                        aborts++;
                    },
            });

        press(view, Event::Return);
        QVERIFY(shows(view, u"q abort"_s));
        press(view, Event::Character('q'));
        QCOMPARE(aborts, 1);
    }

    void configureRefusesReviewWhileProblems() {
        ConfigureModel model(m_manifest, initial());
        int reviews = 0;
        int aborts = 0;
        const auto view = configureView(model, m_theme,
            {
                .review =
                    [&] {
                        reviews++;
                    },
                .abort =
                    [&] {
                        aborts++;
                    },
            });

        press(view, Event::ArrowDown);
        press(view, Event::Return);
        press(view, Event::Character(' '));
        QVERIFY(!model.problems().isEmpty());
        press(view, Event::Escape);

        press(view, Event::Character('3'));
        press(view, Event::Return);
        QCOMPARE(reviews, 0);
        const auto problems = model.problems();
        QVERIFY(shows(view, problems.first()));
        QVERIFY(shows(view, u"Cannot review yet"_s));
        press(view, Event::Escape);
        QVERIFY(!shows(view, u"Cannot review yet"_s));

        press(view, Event::Character('1'));
        press(view, Event::Return);
        press(view, Event::Character(' '));
        QVERIFY(model.problems().isEmpty());
        press(view, Event::Character('3'));
        press(view, Event::Return);
        QCOMPARE(reviews, 1);

        press(view, Event::ArrowDown);
        press(view, Event::Return);
        QCOMPARE(aborts, 1);
        press(view, Event::Character('q'));
        QCOMPARE(aborts, 2);
    }

    void reviewShowsSectionsAndToggles() {
        ReviewModel model(sample());
        const auto view = reviewView(model, m_theme, { .title = u"Caelestia install"_s, .confirmLabel = u"Install"_s });

        for (const auto* text : {
                 "Packages to install (2)",
                 "foot",
                 "Packages to remove (2)",
                 "[x] old",
                 "[x] older",
                 "[x] Back up",
                 "Install",
                 "Change components",
                 "Abort",
             })
            QVERIFY2(shows(view, QString::fromLatin1(text)), text);

        QStringList rows;
        const auto lines = render(view);
        for (const auto& line : lines) {
            if (line.contains(u"[x] old "_s))
                rows << line;
        }
        QCOMPARE(rows.size(), 1);
        QVERIFY(lines.at(1).startsWith(u"┌─[1]─Changes─"_s));
        QVERIFY(lines.at(1).contains(u"┐┌─[2]─Decisions─"_s));
        QVERIFY(lines.at(2).contains(u"Components (1)"_s));
        QVERIFY(lines.at(2).contains(u"││ Packages to remove (2)"_s));
        QVERIFY(lines.at(3).contains(u"││>[x] old"_s));
        QVERIFY(lines.at(18).contains(u"│└"_s));
        QVERIFY(lines.at(19).contains(u"│┌─[3]─Actions─"_s));
        QVERIFY(lines.at(20).contains(u"Install"_s));
        QVERIFY(lines.at(21).contains(u"Change components"_s));
        QVERIFY(lines.at(22).contains(u"Abort"_s));
        QVERIFY(shows(view, u"+ foot"_s));

        press(view, Event::Character(' '));
        QVERIFY(!model.removing(u"old"_s));
        QVERIFY(shows(view, u"[ ] old"_s));
        press(view, Event::ArrowUp);
        QVERIFY(shows(view, u">[ ] old"_s));
        press(view, Event::ArrowDown, 2);
        QVERIFY(shows(view, u">[x] Back up"_s));
        press(view, Event::Character(' '));
        QVERIFY(!model.backup());
    }

    void reviewOptionsShowOnlyWhatIsOffered() {
        const auto optionsOf = [this](const ReviewInput& input) {
            ReviewModel model(input);
            const auto view = reviewView(model, m_theme, { .confirmLabel = u"Install"_s });
            return std::pair{ shows(view, u"Upgrade system"_s), shows(view, u"Back up files"_s) };
        };
        auto input = sample();
        QCOMPARE(optionsOf(input), (std::pair{ false, true }));

        const packages::Package bash{ .name = u"bash"_s, .version = u"1"_s, .source = u"core"_s };
        input.systemUpdates = { { .package = bash, .newVersion = u"2"_s } };
        QCOMPARE(optionsOf(input), (std::pair{ true, true }));

        input.backupFiles.clear();
        QCOMPARE(optionsOf(input), (std::pair{ true, false }));

        QCOMPARE(optionsOf(ReviewInput{}), (std::pair{ false, false }));
    }

    void reviewOffersFlatpakUpgrade() {
        ReviewInput input;
        input.flatpakUpdates = {
            { .application = u"org.example.App"_s,
                .version = u"1.0"_s,
                .newVersion = u"2.0"_s,
                .installation = u"system"_s },
        };
        ReviewModel model(input);
        const auto view = reviewView(model, m_theme, { .confirmLabel = u"Update"_s });

        QVERIFY(shows(view, u"Flatpak updates (1)"_s));
        QVERIFY(shows(view, u"org.example.App 1.0 -> 2.0"_s));
        QVERIFY(shows(view, u"[x] Upgrade Flatpak packages"_s));

        click(view, u"Upgrade Flatpak"_s, 2);
        QVERIFY(!model.flatpakUpgrade());
        QVERIFY(shows(view, u"[ ] Upgrade Flatpak packages"_s));
        QVERIFY(!shows(view, u"Flatpak updates"_s));
    }

    void reviewTogglesConflictOverwrite() {
        ReviewInput input;
        input.plan.conflicts = { { .repoPath = u"b"_s, .dest = u"/home/u/b"_s } };
        ReviewModel model(input);
        const auto view = reviewView(model, m_theme, { .confirmLabel = u"Install"_s });

        QVERIFY(shows(view, u"Overwrite conflicts (1)"_s));
        QVERIFY(shows(view, u"unticked are written as .new"_s));
        QVERIFY(shows(view, u">[ ] /home/u/b"_s));
        press(view, Event::Character(' '));
        QVERIFY(shows(view, u">[x] /home/u/b"_s));
        QCOMPARE(model.choices().conflictsToOverwrite, (QStringList{ u"/home/u/b"_s }));
    }

    void reviewCursorSkipsWrappedLines() {
        ReviewInput input;
        input.warnings = { u"first "_s + u"word "_s.repeated(20), u"second"_s };
        ReviewModel model(input);
        const auto view = reviewView(model, m_theme, { .confirmLabel = u"Install"_s });

        QVERIFY(shows(view, u">! first"_s));
        press(view, Event::ArrowDown);
        QVERIFY(shows(view, u">! second"_s));
        press(view, Event::ArrowUp);
        QVERIFY(shows(view, u">! first"_s));
    }

    void reviewRendersNarrowerThanItsPanes() {
        ftxui::Terminal::SetFallbackSize({ .dimx = 30, .dimy = 10 });
        const auto restore = qScopeGuard([] {
            ftxui::Terminal::SetFallbackSize({ .dimx = 80, .dimy = 24 });
        });
        ReviewModel model(sample());
        const auto view = reviewView(model, m_theme, { .confirmLabel = u"Install"_s });

        QVERIFY(!render(view).isEmpty());
    }

    void reviewKeepsTextWholeWhenNoteDoesNotFit() {
        ftxui::Terminal::SetFallbackSize({ .dimx = 50, .dimy = 24 });
        const auto restore = qScopeGuard([] {
            ftxui::Terminal::SetFallbackSize({ .dimx = 80, .dimy = 24 });
        });
        ReviewInput input;
        input.plan.packagesToInstall = { u"firefox"_s };
        input.installedPackages = { u"firefox"_s };
        ReviewModel model(input);
        const auto view = reviewView(model, m_theme, { .confirmLabel = u"Install"_s });

        QVERIFY(shows(view, u"+ firefox"_s));
        QVERIFY(shows(view, u"(installed)"_s));
    }

    void reviewActionsAndAbort() {
        ReviewModel model(sample());
        QStringList calls;
        const auto view = reviewView(model, m_theme,
            {
                .confirmLabel = u"Install"_s,
                .confirm =
                    [&] {
                        calls << u"confirm"_s;
                    },
                .changeComponents =
                    [&] {
                        calls << u"change"_s;
                    },
                .abort =
                    [&] {
                        calls << u"abort"_s;
                    },
            });

        press(view, Event::Character('3'));
        press(view, Event::ArrowUp);
        press(view, Event::Return);
        press(view, Event::ArrowDown);
        press(view, Event::Return);
        press(view, Event::ArrowDown, 5);
        press(view, Event::Return);
        press(view, Event::Character('q'));
        QCOMPARE(calls, (QStringList{ u"confirm"_s, u"change"_s, u"abort"_s, u"abort"_s }));
    }

    void reviewArrowsStayInPaneOrCycle() {
        ReviewModel model(sample());
        int confirms = 0;
        const auto view = reviewView(model, m_theme,
            {
                .confirmLabel = u"Install"_s,
                .confirm =
                    [&] {
                        confirms++;
                    },
            });

        press(view, Event::ArrowDown, 100);
        QVERIFY(shows(view, u">[x] Back up"_s));
        press(view, Event::Return);
        QCOMPARE(confirms, 0);

        press(view, Event::ArrowLeft);
        QVERIFY(shows(view, u">+ shell"_s));
        press(view, Event::ArrowRight, 2);
        QVERIFY(!shows(view, u">[ ] Back up"_s));
        press(view, Event::Return);
        QCOMPARE(confirms, 1);

        press(view, Event::ArrowRight);
        QVERIFY(shows(view, u">+ shell"_s));
        press(view, Event::ArrowLeft, 2);
        QVERIFY(shows(view, u">[ ] Back up"_s));
    }

    void reviewJumpKeysFocusPanes() {
        ReviewModel model(sample());
        int confirms = 0;
        const auto view = reviewView(model, m_theme,
            {
                .confirmLabel = u"Install"_s,
                .confirm =
                    [&] {
                        confirms++;
                    },
            });

        QVERIFY(!view->OnEvent(Event::Character('b')));
        press(view, Event::Character('1'));
        QVERIFY(shows(view, u">+ shell"_s));
        QVERIFY(!shows(view, u">[x] old"_s));
        press(view, Event::Character('3'));
        QVERIFY(!shows(view, u">+ shell"_s));
        QVERIFY(shows(view, u">Install"_s));
        QVERIFY(model.removing(u"old"_s));
        press(view, Event::Return);
        QCOMPARE(confirms, 1);
        press(view, Event::Character('2'));
        QVERIFY(shows(view, u">[x] old"_s));
    }

    void reviewOffersCloseWhenNothingToDo() {
        ReviewModel model{ ReviewInput{} };
        int confirms = 0;
        const auto view = reviewView(model, m_theme,
            {
                .title = u"Caelestia update"_s,
                .confirmLabel = u"Update"_s,
                .confirm =
                    [&] {
                        confirms++;
                    },
            });

        QVERIFY(shows(view, u"Close"_s));
        QVERIFY(!shows(view, u"Update"_s.append(u" ")));
        press(view, Event::Return);
        QCOMPARE(confirms, 1);
    }

    void asciiViewsUseConsoleGlyphsOnly() {
        ConfigureModel configure(m_manifest, initial(), { { u"browser"_s, { u"zen"_s } } });
        const auto configureComp = configureView(configure, m_theme, {});
        checkConsoleGlyphs(configureComp);
        press(configureComp, Event::Return);
        checkConsoleGlyphs(configureComp);

        ReviewModel review(sample());
        checkConsoleGlyphs(reviewView(review, m_theme, { .confirmLabel = u"Install"_s }));
    }

    void longReviewFitsHeight() {
        ReviewModel model(longReview());
        for (const auto& theme : { m_theme, themeFor(u"xterm") }) {
            const auto view = reviewView(model, theme, { .confirmLabel = u"Install"_s });
            const auto lines = render(view);
            QCOMPARE(lines.size(), 25);
            QVERIFY(lines.constLast().contains(u"q abort"_s));
            QVERIFY(shows(view, u"Install"_s));
            QVERIFY(!shows(view, u"file59"_s));

            press(view, Event::ArrowDown, 59);
            QVERIFY(shows(view, u"file59"_s));
            QVERIFY(!shows(view, u"file0 "_s));
            const auto after = render(view);
            QVERIFY(after.constLast().contains(u"q abort"_s));
        }
    }

    void reviewWheelScrollsHoveredPaneWithoutMovingCursor() {
        ReviewModel model(longReview());
        const auto view = reviewView(model, m_theme, { .confirmLabel = u"Install"_s });
        const auto over = locate(view, u"file0 "_s);

        mouse(view, ftxui::Mouse::WheelDown, over);
        QVERIFY(!shows(view, u"file0 "_s));
        QVERIFY(!shows(view, u">+"_s));
        QCOMPARE(locate(view, u"file2 "_s).y(), over.y() - 1);

        mouse(view, ftxui::Mouse::WheelDown, locate(view, u"Install"_s));
        QCOMPARE(locate(view, u"file2 "_s).y(), over.y() - 1);

        press(view, Event::ArrowDown);
        QVERIFY(shows(view, u"file0 "_s));
        QVERIFY(shows(view, u">+ /home/u/file1 "_s));

        mouse(view, ftxui::Mouse::WheelDown, over);
        mouse(view, ftxui::Mouse::WheelUp, over);
        mouse(view, ftxui::Mouse::WheelUp, over);
        QVERIFY(shows(view, u"file0 "_s));
    }

    void reviewCursorKeepsGapFromEdges() {
        ReviewModel model(longReview());
        const auto view = reviewView(model, m_theme, { .confirmLabel = u"Install"_s });

        press(view, Event::ArrowDown, 30);
        auto lines = render(view);
        auto y = locate(view, u">+ /home/u/file30 "_s).y();
        QVERIFY(y >= 0);
        QVERIFY(lines.at(y + 2).contains(u"file32 "_s));
        QVERIFY(!lines.at(y + 3).contains(u"file"_s));

        press(view, Event::ArrowDown);
        QCOMPARE(locate(view, u">+ /home/u/file31 "_s).y(), y);

        press(view, Event::ArrowUp, 17);
        lines = render(view);
        y = locate(view, u">+ /home/u/file14 "_s).y();
        QVERIFY(y >= 0);
        QVERIFY(lines.at(y - 2).contains(u"file12 "_s));
        QVERIFY(!lines.at(y - 3).contains(u"file"_s));
    }

    void reviewClicksMoveCursorAndDoubleClicksAct() {
        ReviewModel model(sample());
        const auto view = reviewView(model, m_theme, { .confirmLabel = u"Install"_s });
        QVERIFY(shows(view, u">[x] old "_s));

        click(view, u"[x] older"_s);
        QVERIFY(shows(view, u">[x] older"_s));
        QVERIFY(model.removing(u"older"_s));

        click(view, u"foot"_s);
        QVERIFY(shows(view, u">+ foot"_s));
        QVERIFY(!shows(view, u">[x]"_s));

        click(view, u"Options"_s);
        QVERIFY(shows(view, u">[x] Back up"_s));
        click(view, u"Packages to remove"_s);
        QVERIFY(shows(view, u">[x] old "_s));

        click(view, u"Options"_s, 2);
        QVERIFY(model.backup());
        click(view, u"[x] older"_s, 2);
        QVERIFY(!model.removing(u"older"_s));
        QVERIFY(shows(view, u">[ ] older"_s));
    }

    void reviewDoubleClickRunsAction() {
        ReviewModel model(sample());
        int confirmed = 0;
        int aborted = 0;
        const auto view = reviewView(model, m_theme,
            {
                .confirmLabel = u"Install"_s,
                .confirm =
                    [&] {
                        confirmed++;
                    },
                .abort =
                    [&] {
                        aborted++;
                    },
            });

        click(view, u"Abort"_s);
        QVERIFY(shows(view, u">Abort"_s));
        QCOMPARE(aborted, 0);
        click(view, u"Install"_s, 2);
        QCOMPARE(confirmed, 1);
        QCOMPARE(aborted, 0);
    }

    void configureClicksMoveCursorAndDoubleClicksAct() {
        ConfigureModel model(m_manifest, initial());
        int aborted = 0;
        const auto view = configureView(model, m_theme,
            {
                .abort =
                    [&] {
                        aborted++;
                    },
            });

        click(view, u"browser"_s);
        QVERIFY(shows(view, u">browser"_s));
        QVERIFY(shows(view, u"[ ] zen"_s));

        click(view, u"[ ] zen"_s);
        QVERIFY(shows(view, u">[ ] zen"_s));
        QVERIFY(!model.picked(u"browser"_s, u"zen"_s));
        click(view, u"picked"_s);
        QVERIFY(shows(view, u">[x] firefox"_s));
        click(view, u"picked"_s, 2);
        QVERIFY(model.picked(u"browser"_s, u"firefox"_s));
        click(view, u"[ ] zen"_s, 2);
        QVERIFY(model.picked(u"browser"_s, u"zen"_s));

        click(view, u"aur_helper"_s, 2);
        QVERIFY(shows(view, u">(*) paru"_s));

        click(view, u"Abort"_s);
        QVERIFY(shows(view, u">Abort"_s));
        QCOMPARE(aborted, 0);
        QTest::qWait(450);
        click(view, u"Abort"_s);
        QCOMPARE(aborted, 0);
        click(view, u"Abort"_s);
        QCOMPARE(aborted, 1);
    }

    void configureClickSkipsUnpickedWhenGroupIsFull() {
        const auto manifest = caelestia::dots::parseManifest(QString::fromUtf8(R"(
version = 1

[[groups]]
name = "extras"
max = 2
[[groups.members]]
name = "a"
[[groups.members]]
name = "b"
[[groups.members]]
name = "c"
)"));
        Config config;
        config.groups[u"extras"_s] = { u"b"_s, u"c"_s };
        ConfigureModel model(manifest, config);
        const auto view = configureView(model, m_theme, {});

        click(view, u"[x] c"_s);
        QVERIFY(shows(view, u">[x] c"_s));
        click(view, u"[ ] a"_s, 2);
        QVERIFY(shows(view, u">[x] b"_s));
        QVERIFY(!model.picked(u"extras"_s, u"a"_s));
    }
};

} // namespace

QTEST_APPLESS_MAIN(ViewTest)

#include "view_test.moc"
