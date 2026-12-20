#include <qtest.h>

#include "tui/splashtimeline.hpp"

using namespace std::chrono_literals;
using caelestia::cli::tui::k_exitDuration;
using caelestia::cli::tui::logoExitState;
using caelestia::cli::tui::logoStateAt;
using caelestia::cli::tui::Prompt;
using caelestia::cli::tui::promptAt;
using caelestia::cli::tui::wordmarkExitLetters;
using caelestia::cli::tui::wordmarkLettersAt;

namespace {

constexpr double k_tolerance = 1e-6;

#define QCOMPARE_NEAR(actual, expected)                                                                                \
    QVERIFY2(qAbs((actual) - (expected)) < k_tolerance, qPrintable(QString::number(actual)))

class SplashTimelineTest : public QObject {
    Q_OBJECT

private slots:

    void logoAtStart() {
        const auto state = logoStateAt(0ms);
        QCOMPARE_NEAR(state.rotation, 0.0);
        QCOMPARE_NEAR(state.scale, 0.0);
        QCOMPARE_NEAR(state.opacity, 0.0);
        QCOMPARE_NEAR(state.blur, 1.0);
        for (const auto& star : state.stars)
            QCOMPARE_NEAR(star.opacity, 0.0);
    }

    void logoKeyframes() {
        QCOMPARE_NEAR(logoStateAt(600ms).opacity, 1.0);
        QCOMPARE_NEAR(logoStateAt(900ms).blur, 0.0);
        QCOMPARE_NEAR(logoStateAt(1000ms).rotation, 750.0);
        QCOMPARE_NEAR(logoStateAt(1000ms).scale, 1.08);
        QCOMPARE_NEAR(logoStateAt(1200ms).scale, 0.975);
        QCOMPARE_NEAR(logoStateAt(1300ms).rotation, 713.0);
        QCOMPARE_NEAR(logoStateAt(1650ms).rotation, 723.0);
    }

    void logoSettled() {
        const auto state = logoStateAt(2100ms);
        QCOMPARE_NEAR(state.rotation, 720.0);
        QCOMPARE_NEAR(state.scale, 1.0);
        for (const auto& star : state.stars) {
            QCOMPARE_NEAR(star.opacity, 1.0);
            QCOMPARE_NEAR(star.yOffset, 0.0);
        }
    }

    void starsIntro() {
        QCOMPARE_NEAR(logoStateAt(1099ms).stars[0].opacity, 0.0);
        QCOMPARE_NEAR(logoStateAt(1600ms).stars[0].scale, 1.08);
        for (const auto& star : logoStateAt(2500ms).stars) {
            QCOMPARE_NEAR(star.yOffset, 0.0);
            QCOMPARE_NEAR(star.scale, 1.0);
        }
    }

    void starsIdle() {
        QCOMPARE_NEAR(logoStateAt(7500ms).stars[0].yOffset, -5.0);
        QCOMPARE_NEAR(logoStateAt(7500ms).stars[0].scale, 1.08);
        QCOMPARE_NEAR(logoStateAt(8500ms).stars[1].yOffset, 5.0);
        QCOMPARE_NEAR(logoStateAt(8500ms).stars[1].scale, 1.12);
        QCOMPARE_NEAR(logoStateAt(8000ms).stars[2].yOffset, -5.0);
        QCOMPARE_NEAR(logoStateAt(8000ms).stars[2].scale, 1.08);
        QCOMPARE_NEAR(logoStateAt(12500ms).stars[0].yOffset, 0.0);
        QCOMPARE_NEAR(logoStateAt(12500ms).stars[0].scale, 1.0);
    }

    void starsIdleStepped() {
        const auto held = logoStateAt(3000ms);
        const auto before = logoStateAt(3499ms);
        for (std::size_t i = 0; i < held.stars.size(); i++) {
            QCOMPARE_NEAR(before.stars[i].yOffset, held.stars[i].yOffset);
            QCOMPARE_NEAR(before.stars[i].scale, held.stars[i].scale);
        }
        QVERIFY(qAbs(logoStateAt(3500ms).stars[0].yOffset - held.stars[0].yOffset) > k_tolerance);
    }

    void wordmarkLetters() {
        QCOMPARE(wordmarkLettersAt(2100ms), 0);
        QCOMPARE(wordmarkLettersAt(2160ms), 1);
        QCOMPARE(wordmarkLettersAt(2640ms), 9);
        QCOMPARE(wordmarkLettersAt(60000ms), 9);
    }

    void promptBlink() {
        QCOMPARE(promptAt(2699ms), Prompt::Hidden);
        QCOMPARE(promptAt(2700ms), Prompt::Dim);
        QCOMPARE(promptAt(3700ms), Prompt::Bright);
        QCOMPARE(promptAt(4700ms), Prompt::Dim);
    }

    void exitStartsFromCurrentState() {
        const auto from = logoStateAt(7500ms);
        const auto state = logoExitState(from, 0ms);
        QCOMPARE_NEAR(state.rotation, from.rotation);
        QCOMPARE_NEAR(state.scale, from.scale);
        QCOMPARE_NEAR(state.opacity, from.opacity);
        QCOMPARE_NEAR(state.blur, from.blur);
        for (std::size_t i = 0; i < from.stars.size(); i++) {
            QCOMPARE_NEAR(state.stars[i].opacity, from.stars[i].opacity);
            QCOMPARE_NEAR(state.stars[i].scale, from.stars[i].scale);
            QCOMPARE_NEAR(state.stars[i].yOffset, from.stars[i].yOffset);
        }
    }

    void exitStartsImmediately() {
        const auto from = logoStateAt(3000ms);
        const auto state = logoExitState(from, 16ms);
        QVERIFY(state.scale < from.scale);
        QVERIFY(state.rotation < from.rotation);
        for (std::size_t i = 0; i < from.stars.size(); i++)
            QVERIFY(state.stars[i].scale < from.stars[i].scale);
    }

    void exitStarsLeaveFirst() {
        const auto state = logoExitState(logoStateAt(3000ms), 160ms);
        for (const auto& star : state.stars) {
            QCOMPARE_NEAR(star.opacity, 0.0);
            QCOMPARE_NEAR(star.scale, 0.0);
        }
        QVERIFY(state.scale > 0);
        QVERIFY(state.opacity > 0);
    }

    void exitCollapsesLogo() {
        const auto state = logoExitState(logoStateAt(3000ms), k_exitDuration);
        QCOMPARE_NEAR(state.rotation, 360.0);
        QCOMPARE_NEAR(state.scale, 0.0);
        QCOMPARE_NEAR(state.opacity, 0.0);
        QCOMPARE_NEAR(state.blur, 1.0);
    }

    void exitUntypesWordmark() {
        QCOMPARE(wordmarkExitLetters(9, 0ms), 9);
        QCOMPARE(wordmarkExitLetters(9, 20ms), 8);
        QCOMPARE(wordmarkExitLetters(9, 180ms), 0);
        QCOMPARE(wordmarkExitLetters(3, 400ms), 0);
    }
};

} // namespace

QTEST_APPLESS_MAIN(SplashTimelineTest)

#include "splashtimeline_test.moc"
