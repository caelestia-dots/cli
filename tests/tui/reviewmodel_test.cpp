#include <qtemporaryfile.h>
#include <qtest.h>

#include "tui/reviewmodel.hpp"

namespace packages = caelestia::packages;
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
        input.plan.enabled = { u"shell"_s };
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

    void componentsMarkAddedAndRemoved() {
        using Kind = ReviewSection::Kind;
        ReviewInput input;
        input.plan.enabled = { u"shell"_s, u"zen"_s };
        input.newComponents = { u"zen"_s };
        input.removedComponents = { u"old"_s };
        input.plan.packagesToRemove = { u"old"_s };

        auto sections = ReviewModel(input).sections();
        QCOMPARE(sections.size(), 2);
        QCOMPARE(sections.first().title, u"Components (3)"_s);
        QCOMPARE(sections.first().lines, (QStringList{ u"shell"_s, u"zen"_s, u"old"_s }));
        QCOMPARE(sections.first().lineKinds, (QList<Kind>{ Kind::Add, Kind::Add, Kind::Remove }));
        QCOMPARE(sections.first().toggle, ReviewSection::Toggle::None);
        QCOMPARE(sections.last().toggle, ReviewSection::Toggle::Removal);

        input.update = true;
        sections = ReviewModel(input).sections();
        QCOMPARE(sections.first().title, u"Components (2)"_s);
        QCOMPARE(sections.first().lines, (QStringList{ u"zen"_s, u"old"_s }));
        QCOMPARE(sections.first().lineKinds, (QList<Kind>{ Kind::Add, Kind::Remove }));

        ReviewInput removalOnly;
        removalOnly.removedComponents = { u"old"_s };
        QVERIFY(!ReviewModel(removalOnly).nothingToDo());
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
        QCOMPARE(model.choices().packagesToRemove, model.removable());

        model.toggleRemoval(u"old"_s);
        QVERIFY(!model.removing(u"old"_s));
        QCOMPARE(model.choices().packagesToRemove, (QStringList{ u"older"_s }));

        model.toggleRemoval(u"old"_s);
        QVERIFY(model.removing(u"old"_s));

        model.toggleRemoval(u"unknown"_s);
        QVERIFY(!model.removing(u"unknown"_s));
    }

    void backupDefaultsOffWhenOneExists() {
        ReviewInput input;
        input.offerBackup = true;
        QVERIFY(ReviewModel(input).backup());

        input.backupExists = true;
        ReviewModel model(input);
        QVERIFY(!model.backup());
        model.toggleBackup();
        QVERIFY(model.choices().backup);
    }

    void nothingToDoForEmptyInput() {
        QVERIFY(ReviewModel(ReviewInput{}).nothingToDo());
        QVERIFY(!ReviewModel(sample()).nothingToDo());

        ReviewInput input;
        input.subjects = { u"x"_s };
        QVERIFY(!ReviewModel(input).nothingToDo());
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

    void installListsEveryDefaultApp() {
        ReviewInput input;
        input.currentApps = { { u"browser"_s, { u"firefox"_s } }, { u"shell"_s, { u"fish"_s } } };
        input.appChanges = { { u"browser"_s, { u"zen"_s } } };
        QCOMPARE(
            ReviewModel(input).sections().constFirst().lines, (QStringList{ u"browser: zen"_s, u"shell: fish"_s }));

        input.appChanges.clear();
        const ReviewModel unchanged(input);
        QCOMPARE(unchanged.sections().constFirst().lines, (QStringList{ u"browser: firefox"_s, u"shell: fish"_s }));
        QVERIFY(unchanged.nothingToDo());
    }

    void updateListsChangedDefaultAppsOnly() {
        ReviewInput input;
        input.update = true;
        input.currentApps = { { u"browser"_s, { u"firefox"_s } }, { u"shell"_s, { u"fish"_s } } };
        input.appChanges = { { u"browser"_s, { u"zen"_s } }, { u"editor"_s, { u"foot"_s, u"nvim"_s } } };
        QCOMPARE(ReviewModel(input).sections().constFirst().lines,
            (QStringList{ u"browser: firefox -> zen"_s, u"editor: foot nvim"_s }));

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
                QVERIFY(text.contains(u"  "_s + line));
        }
        QVERIFY(ReviewModel(ReviewInput{}).text().isEmpty());
    }
};

} // namespace

QTEST_APPLESS_MAIN(ReviewModelTest)

#include "reviewmodel_test.moc"
