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

    void legacyRowOnlyWhenOffered() {
        ReviewModel none{ ReviewInput{} };
        none.toggleClearLegacy();
        none.toggleBackup();
        QVERIFY(!none.clearLegacy());
        QVERIFY(!none.backup());

        ReviewInput input;
        input.offerLegacyClear = true;
        ReviewModel model(input);
        QVERIFY(model.clearLegacy());
        model.toggleClearLegacy();
        QVERIFY(!model.choices().clearLegacy);
    }

    void nothingToDoForEmptyInput() {
        QVERIFY(ReviewModel(ReviewInput{}).nothingToDo());
        QVERIFY(!ReviewModel(sample()).nothingToDo());

        ReviewInput input;
        input.subjects = { u"x"_s };
        QVERIFY(!ReviewModel(input).nothingToDo());
    }

    void textMatchesSections() {
        const ReviewModel model(sample());
        const auto sections = model.sections();
        QStringList titles;
        for (const auto& section : sections)
            titles << section.title;
        QCOMPARE(titles, (QStringList{ u"Components (1)"_s, u"System upgrades (1)"_s, u"Dots changes (1)"_s,
                             u"Packages to install (2)"_s, u"Packages to remove (2)"_s, u"Files to place (1)"_s,
                             u"Conflicts (written as .new) (1)"_s, u"Files to delete (1)"_s, u"Warnings (1)"_s }));
        QCOMPARE(sections.at(1).lines, (QStringList{ u"bash 1 -> 2"_s }));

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
