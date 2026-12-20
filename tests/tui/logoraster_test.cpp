#include <qtest.h>

#include <string_view>

#include "tui/logoraster.hpp"

using caelestia::cli::tui::k_logoRestPitch;
using caelestia::cli::tui::LogoCell;
using caelestia::cli::tui::LogoFrame;
using caelestia::cli::tui::LogoState;
using caelestia::cli::tui::LogoViewport;
using caelestia::cli::tui::rasterise;

namespace {

constexpr std::string_view k_ramp = " .:-=+*#%@";

LogoState rest() {
    return {
        .rotation = 720,
        .scale = 1,
        .opacity = 1,
        .blur = 0,
        .stars = { { { .opacity = 1, .scale = 1 }, { .opacity = 1, .scale = 1 }, { .opacity = 1, .scale = 1 } } },
    };
}

LogoViewport viewport() {
    return { .cols = 80, .rows = 24, .centreCol = 40.0, .centreRow = 12.0, .pitch = k_logoRestPitch };
}

const LogoCell& cellFor(const LogoFrame& frame, double x, double y) {
    const int col = qFloor(40 + (x - 64) / k_logoRestPitch);
    const int row = qFloor(12 + (y - 45.19) / (2 * k_logoRestPitch));
    return frame.at(col, row);
}

int countGlyph(const LogoFrame& frame, char glyph) {
    int count = 0;
    for (int row = 0; row < frame.rows(); row++)
        for (int col = 0; col < frame.cols(); col++)
            if (frame.at(col, row).glyph == glyph)
                count++;
    return count;
}

class LogoRasterTest : public QObject {
    Q_OBJECT

private slots:

    void restIsBounded() {
        const auto frame = rasterise(rest(), viewport());
        bool any = false;
        for (int row = 0; row < frame.rows(); row++) {
            for (int col = 0; col < frame.cols(); col++) {
                if (frame.at(col, row).glyph == ' ')
                    continue;
                any = true;
                QVERIFY(col >= 16 && col <= 63);
                QVERIFY(row >= 3 && row <= 20);
            }
        }
        QVERIFY(any);
    }

    void layerColours() {
        const auto frame = rasterise(rest(), viewport());
        const auto& crescent = cellFor(frame, 75, 15);
        QVERIFY(crescent.glyph != ' ');
        QVERIFY(crescent.accent);
        const auto& orbit = cellFor(frame, 30, 58);
        QVERIFY(orbit.glyph != ' ');
        QVERIFY(!orbit.accent);
        const auto& star = cellFor(frame, 98, 9);
        QVERIFY(star.glyph != ' ');
        QVERIFY(star.accent);
    }

    void transparent() {
        auto state = rest();
        state.opacity = 0;
        for (auto& star : state.stars)
            star.opacity = 0;
        const auto frame = rasterise(state, viewport());
        QCOMPARE(countGlyph(frame, ' '), frame.cols() * frame.rows());
    }

    void fullTurn() {
        auto turned = rest();
        turned.rotation = 0;
        const auto a = rasterise(rest(), viewport());
        const auto b = rasterise(turned, viewport());
        for (int row = 0; row < a.rows(); row++)
            for (int col = 0; col < a.cols(); col++)
                QCOMPARE(a.at(col, row).glyph, b.at(col, row).glyph);
    }

    void halfTurn() {
        auto state = rest();
        state.rotation = 180;
        const auto frame = rasterise(state, viewport());
        const auto& cell = cellFor(frame, 53, 75.38);
        QVERIFY(cell.glyph != ' ');
        QVERIFY(cell.accent);
    }

    void starHidden() {
        auto state = rest();
        state.stars[0].opacity = 0;
        const auto frame = rasterise(state, viewport());
        QCOMPARE(cellFor(frame, 98, 9).glyph, ' ');
    }

    void blurSoftens() {
        auto blurred = rest();
        blurred.blur = 1;
        QVERIFY(countGlyph(rasterise(blurred, viewport()), '@') < countGlyph(rasterise(rest(), viewport()), '@'));
    }

    void quarterTurn() {
        auto state = rest();
        state.rotation = 90;
        const auto turnedFrame = rasterise(state, viewport());
        const auto& turned = cellFor(turnedFrame, 94.19, 56.19);
        QVERIFY(turned.glyph != ' ');
        QVERIFY(turned.accent);
        state.rotation = -90;
        const auto mirroredFrame = rasterise(state, viewport());
        const auto& mirrored = cellFor(mirroredFrame, 94.19, 56.19);
        QVERIFY(mirrored.glyph == ' ' || !mirrored.accent);
    }

    void cullKeepsFrame() {
        const LogoViewport wide = {
            .cols = 200,
            .rows = 60,
            .centreCol = 100.0,
            .centreRow = 30.0,
            .pitch = k_logoRestPitch,
        };
        const auto small = rasterise(rest(), viewport());
        const auto large = rasterise(rest(), wide);
        constexpr int k_shiftCols = 60;
        constexpr int k_shiftRows = 18;
        for (int row = 0; row < large.rows(); row++) {
            for (int col = 0; col < large.cols(); col++) {
                const int smallCol = col - k_shiftCols;
                const int smallRow = row - k_shiftRows;
                const bool inside =
                    smallCol >= 0 && smallCol < small.cols() && smallRow >= 0 && smallRow < small.rows();
                const auto& cell = large.at(col, row);
                if (!inside) {
                    QCOMPARE(cell.glyph, ' ');
                    continue;
                }
                const auto& expected = small.at(smallCol, smallRow);
                QCOMPARE(cell.glyph, expected.glyph);
                QCOMPARE(cell.accent, expected.accent);
            }
        }
    }

    void glyphsInRamp() {
        const auto frame = rasterise(rest(), viewport());
        for (int row = 0; row < frame.rows(); row++)
            for (int col = 0; col < frame.cols(); col++)
                QVERIFY(k_ramp.find(frame.at(col, row).glyph) != std::string_view::npos);
    }
};

} // namespace

QTEST_APPLESS_MAIN(LogoRasterTest)

#include "logoraster_test.moc"
