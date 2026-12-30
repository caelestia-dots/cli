#include <qtemporaryfile.h>
#include <qtest.h>

#include <algorithm>

#include "tui/reviewmodel.hpp"

namespace packages = caelestia::packages;
using caelestia::cli::tui::ReviewChoices;
using caelestia::cli::tui::ReviewInput;
using caelestia::cli::tui::ReviewModel;
using caelestia::cli::tui::ReviewSection;
using Qt::StringLiterals::operator""_s;

namespace {

class ReviewModelTest : public QObject {
    Q_OBJECT

private:
    [[nodiscard]] static ReviewInput sample() {
        ReviewInput input;
        input.plan.newlyEnabled = { u"shell"_s };
        input.plan.packagesToInstall = { u"foot"_s, u"fish"_s };
        input.plan.packagesToRemove = { u"old"_s, u"older"_s };
        input.plan.place = { { .repoPath = u"a"_s, .dest = u"/home/u/a"_s } };
        input.plan.conflicts = { { .repoPath = u"b"_s, .dest = u"/home/u/b"_s } };
        input.plan.deletes = { u"/home/u/c"_s };
        input.warnings = { u"careful"_s };
        input.subjects = { u"feat: x"_s };
        const packages::Package bash{ .name = u"bash"_s, .version = u"1"_s, .source = u"core"_s };
        const packages::Update update{ .package = bash, .newVersion = u"2"_s };
        input.systemUpdates = { update };
        return input;
    }

private slots:

    void emptySectionsAreOmitted() {
        ReviewInput input;
        input.plan.packagesToInstall = { u"foot"_s, u"fish"_s };
        const auto sections = ReviewModel(input).sections();
        QCOMPARE(sections.size(), 1);
        QCOMPARE(sections.first().title, u"Packages to install (2)"_s);
        QCOMPARE(sections.first().kind, ReviewSection::Kind::Add);
    }

    void fileChangesMarkEachLine() {
        using Kind = ReviewSection::Kind;
        QTemporaryFile existing;
        QVERIFY(existing.open());

        ReviewInput input;
        input.plan.place = {
            { .repoPath = u"a"_s, .dest = u"/nonexistent/a"_s },
            { .repoPath = u"b"_s, .dest = existing.fileName() },
        };
        input.plan.deletes = { u"/nonexistent/c"_s };
        const auto sections = ReviewModel(input).sections();
        QCOMPARE(sections.size(), 1);
        QCOMPARE(sections.first().title, u"File changes (3)"_s);
        QCOMPARE(
            sections.first().lines, (QStringList{ u"/nonexistent/a"_s, existing.fileName(), u"/nonexistent/c"_s }));
        QCOMPARE(sections.first().lineKinds, (QList<Kind>{ Kind::Add, Kind::Modify, Kind::Remove }));
    }

    void componentsListAddedThenDropped() {
        using Kind = ReviewSection::Kind;
        ReviewInput input;
        input.plan.newlyEnabled = { u"shell"_s, u"zen"_s };
        input.plan.dropped = { u"old"_s };
        input.plan.packagesToRemove = { u"old"_s };

        const auto sections = ReviewModel(input).sections();
        QCOMPARE(sections.size(), 2);
        QCOMPARE(sections.first().title, u"Components (3)"_s);
        QCOMPARE(sections.first().lines, (QStringList{ u"shell"_s, u"zen"_s, u"old"_s }));
        QCOMPARE(sections.first().lineKinds, (QList<Kind>{ Kind::Add, Kind::Add, Kind::Remove }));
        QCOMPARE(sections.first().toggle, ReviewSection::Toggle::None);
        QCOMPARE(sections.last().toggle, ReviewSection::Toggle::Removal);
    }

    void aurHelpersLeadPackagesToInstall() {
        ReviewInput input;
        input.plan.aurHelpersToInstall = { u"paru"_s };
        input.plan.packagesToInstall = { u"foot"_s, u"paru"_s };
        const auto sections = ReviewModel(input).sections();
        QCOMPARE(sections.size(), 1);
        QCOMPARE(sections.first().title, u"Packages to install (2)"_s);
        QCOMPARE(sections.first().lines, (QStringList{ u"paru"_s, u"foot"_s }));
    }

    void conflictsDefaultToNewAndToggle() {
        ReviewModel model(sample());
        QVERIFY(!model.overwriting(u"/home/u/b"_s));
        QVERIFY(model.choices().conflictsToOverwrite.isEmpty());

        model.toggleOverwrite(u"/home/u/b"_s);
        QVERIFY(model.overwriting(u"/home/u/b"_s));
        QCOMPARE(model.choices().conflictsToOverwrite, (QStringList{ u"/home/u/b"_s }));

        model.toggleOverwrite(u"/home/u/unknown"_s);
        QVERIFY(!model.overwriting(u"/home/u/unknown"_s));
    }

    void removalsDefaultToAllAndToggle() {
        ReviewModel model(sample());
        QCOMPARE(model.removable(), (QStringList{ u"old"_s, u"older"_s }));
        QVERIFY(model.removing(u"old"_s));
        QVERIFY(model.choices().packagesToKeep.isEmpty());

        model.toggleRemoval(u"old"_s);
        QVERIFY(!model.removing(u"old"_s));
        QCOMPARE(model.choices().packagesToKeep, (QStringList{ u"old"_s }));

        model.toggleRemoval(u"old"_s);
        QVERIFY(model.removing(u"old"_s));

        model.toggleRemoval(u"unknown"_s);
        QVERIFY(!model.removing(u"unknown"_s));
    }

    void installNotesMarkInstalled() {
        ReviewInput input;
        input.plan.packagesToInstall = { u"foot"_s, u"fish"_s };
        input.installedPackages = { u"fish"_s };

        QCOMPARE(ReviewModel(input).sections().constFirst().notes, (QStringList{ QString(), u"installed"_s }));
        QVERIFY(ReviewModel(input).text().contains(u"  fish (installed)"_s));
    }

    void removalNotesFollowToggles() {
        ReviewInput input;
        input.plan.packagesToRemove = { u"lib"_s, u"app"_s, u"opt"_s };
        input.plan.removedPackages[u"lib"_s] = {
            { .name = u"lib"_s, .dependents = { .required = { u"app"_s }, .optional = {} } },
        };
        input.plan.removedPackages[u"app"_s] = { { .name = u"app"_s, .dependents = {} } };
        input.plan.removedPackages[u"opt"_s] = {
            { .name = u"opt"_s, .dependents = { .required = {}, .optional = { u"x"_s, u"y"_s } } },
        };
        ReviewModel model(input);
        const auto notes = [&model] {
            return model.sections().constFirst().notes;
        };

        QCOMPARE(notes(), (QStringList{ u"remove"_s, u"remove"_s, u"remove · 2 optional"_s }));

        model.toggleRemoval(u"app"_s);
        QCOMPARE(notes(), (QStringList{ u"mark as dep · needed by app"_s, u"keep"_s, u"remove · 2 optional"_s }));
    }

    void removalNotesCountExtraDependents() {
        ReviewInput input;
        input.plan.packagesToRemove = { u"lib"_s };
        input.plan.removedPackages[u"lib"_s] = {
            { .name = u"lib"_s, .dependents = { .required = { u"a"_s, u"b"_s, u"c"_s }, .optional = {} } },
        };

        QCOMPARE(ReviewModel(input).sections().constFirst().notes, QStringList{ u"mark as dep · needed by a +2"_s });
    }

    void upgradeOfferedOnlyWithSystemUpdates() {
        ReviewModel none{ ReviewInput{} };
        QVERIFY(!none.offersUpgrade());
        QVERIFY(!none.upgrade());
        none.toggleUpgrade();
        QVERIFY(!none.choices().upgrade);

        ReviewModel model(sample());
        QVERIFY(model.offersUpgrade());
        QVERIFY(model.upgrade());
        QVERIFY(model.choices().upgrade);
        model.toggleUpgrade();
        QVERIFY(!model.upgrade());
        QVERIFY(!model.choices().upgrade);
    }

    void upgradeSectionFollowsChoice() {
        const auto hasUpgrades = [](const ReviewModel& model) {
            const auto sections = model.sections();
            return std::ranges::any_of(sections, [](const ReviewSection& section) {
                return section.title.startsWith(u"System upgrades"_s);
            });
        };

        ReviewModel model(sample());
        QVERIFY(hasUpgrades(model));
        model.toggleUpgrade();
        QVERIFY(!hasUpgrades(model));
        model.toggleUpgrade();
        QVERIFY(hasUpgrades(model));
    }

    void choicesCarryUpgrade() {
        ReviewModel model(sample());
        ReviewChoices expected;
        expected.upgrade = true;
        QCOMPARE(model.choices(), expected);
        model.toggleUpgrade();
        QVERIFY(model.choices() != expected);
    }

    void backupOfferedOnlyWhenOverwriting() {
        QTemporaryFile existing;
        QVERIFY(existing.open());

        ReviewInput input;
        input.backupFiles = { u"/nonexistent/a"_s };
        ReviewModel missing(input);
        QVERIFY(!missing.offersBackup());
        QVERIFY(!missing.backup());
        missing.toggleBackup();
        QVERIFY(!missing.choices().backup);

        input.backupFiles << existing.fileName();
        ReviewModel model(input);
        QVERIFY(model.offersBackup());
        QVERIFY(model.backup());
        QVERIFY(model.choices().backup);

        input.backupFiles.clear();
        QVERIFY(!ReviewModel(input).offersBackup());
    }

    void backupOverwriteWarning() {
        QTemporaryFile existing;
        QVERIFY(existing.open());

        ReviewInput input;
        input.backupFiles = { existing.fileName() };
        QVERIFY(!ReviewModel(input).warnsBackupOverwrite());

        input.backupExists = true;
        ReviewModel model(input);
        QVERIFY(model.warnsBackupOverwrite());
        model.toggleBackup();
        QVERIFY(!model.warnsBackupOverwrite());
    }

    void flatpakUpdatesDefaultOnAndToggle() {
        ReviewInput input;
        input.flatpakUpdates = {
            { .application = u"org.example.App"_s,
                .version = u"1.0"_s,
                .newVersion = u"2.0"_s,
                .installation = u"system"_s },
            { .application = u"org.example.Tool"_s,
                .version = QString(),
                .newVersion = u"3.0"_s,
                .installation = u"user"_s },
        };
        ReviewModel model(input);
        QVERIFY(model.offersFlatpakUpgrade());
        QVERIFY(model.flatpakUpgrade());
        QVERIFY(model.choices().flatpakUpgrade);
        QVERIFY(!model.nothingToDo());

        const auto sections = model.sections();
        QCOMPARE(sections.size(), 1);
        QCOMPARE(sections.first().title, u"Flatpak updates (2)"_s);
        QCOMPARE(
            sections.first().lines, (QStringList{ u"org.example.App 1.0 -> 2.0"_s, u"org.example.Tool 3.0 (user)"_s }));

        model.toggleFlatpakUpgrade();
        QVERIFY(!model.flatpakUpgrade());
        QVERIFY(!model.choices().flatpakUpgrade);
        QVERIFY(model.sections().isEmpty());

        QVERIFY(!ReviewModel(ReviewInput{}).offersFlatpakUpgrade());
        QVERIFY(!ReviewModel(ReviewInput{}).flatpakUpgrade());
        ReviewModel none{ ReviewInput{} };
        none.toggleFlatpakUpgrade();
        QVERIFY(!none.choices().flatpakUpgrade);
    }

    void nothingToDoForEmptyInput() {
        QVERIFY(ReviewModel(ReviewInput{}).nothingToDo());
        QVERIFY(!ReviewModel(sample()).nothingToDo());

        ReviewInput input;
        input.subjects = { u"x"_s };
        QVERIFY(!ReviewModel(input).nothingToDo());

        ReviewInput upgradeOnly;
        upgradeOnly.systemUpdates = sample().systemUpdates;
        QVERIFY(!ReviewModel(upgradeOnly).nothingToDo());

        ReviewInput flatpakOnly;
        flatpakOnly.flatpakUpdates = {
            { .application = u"org.example.App"_s,
                .version = u"1.0"_s,
                .newVersion = u"2.0"_s,
                .installation = u"system"_s },
        };
        QVERIFY(!ReviewModel(flatpakOnly).nothingToDo());
    }

    void appChangesAreListedAndCountAsChanges() {
        ReviewInput input;
        input.appChanges = { { u"editor"_s, { u"foot"_s, u"nvim"_s } }, { u"browser"_s, { u"zen"_s } } };
        const ReviewModel model(input);
        QVERIFY(!model.nothingToDo());
        const auto sections = model.sections();
        QCOMPARE(sections.size(), 1);
        QCOMPARE(sections.first().title, u"Default apps (2)"_s);
        QCOMPARE(sections.first().lines, (QStringList{ u"browser: zen"_s, u"editor: foot nvim"_s }));
        QCOMPARE(model.text(), (QStringList{ u"Default apps (2)"_s, u"  browser: zen"_s, u"  editor: foot nvim"_s }));
    }

    void appsListOnlyChanges() {
        ReviewInput input;
        input.currentApps = { { u"browser"_s, { u"firefox"_s } }, { u"shell"_s, { u"fish"_s } } };
        input.appChanges = { { u"browser"_s, { u"zen-browser"_s } }, { u"editor"_s, { u"foot"_s, u"nvim"_s } } };
        QCOMPARE(ReviewModel(input).sections().constFirst().lines,
            (QStringList{ u"browser: firefox -> zen-browser"_s, u"editor: foot nvim"_s }));

        input.appChanges.clear();
        QVERIFY(ReviewModel(input).sections().isEmpty());
    }

    void textMatchesSections() {
        const ReviewModel model(sample());
        const auto sections = model.sections();
        QStringList titles;
        for (const auto& section : sections)
            titles << section.title;
        QCOMPARE(titles, (QStringList{ u"Components (1)"_s, u"Dots changes (1)"_s, u"Packages to install (2)"_s,
                             u"Packages to remove (2)"_s, u"File changes (2)"_s, u"Overwrite conflicts (1)"_s,
                             u"System upgrades (1)"_s, u"Warnings (1)"_s }));
        QCOMPARE(sections.at(6).lines, (QStringList{ u"bash 1 -> 2"_s }));

        const auto text = model.text();
        QCOMPARE(text.first(), u"Components (1)"_s);
        for (const auto& section : sections) {
            QVERIFY(text.contains(section.title));
            for (const auto& line : section.lines)
                QVERIFY(std::ranges::any_of(text, [&line](const QString& printed) {
                    return printed.startsWith(u"  "_s + line);
                }));
        }
        QVERIFY(ReviewModel(ReviewInput{}).text().isEmpty());
    }
};

} // namespace

QTEST_APPLESS_MAIN(ReviewModelTest)

#include "reviewmodel_test.moc"
