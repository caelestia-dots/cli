#include "tui/logoraster.hpp"

#include <qmath.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <string_view>

#include "tui/logodata.hpp"

namespace caelestia::cli::tui {

namespace {

constexpr std::string_view k_ramp = " .:-=+*#%@";
constexpr int k_samplesX = 3;
constexpr int k_samplesY = 4;
constexpr int k_sampleCount = k_samplesX * k_samplesY;
constexpr double k_blurRadius = 9;
constexpr double k_centreX = k_logoWidth / 2;
constexpr double k_centreY = k_logoHeight / 2;
constexpr double k_idleMargin = 8;

struct Point {
    double x;
    double y;
};

constexpr std::array<Point, 3> k_starCentres = {
    Point{ .x = 98.19, .y = 9.32 },
    Point{ .x = 113.43, .y = 20.44 },
    Point{ .x = 112.76, .y = 68.86 },
};

struct Frame {
    const LogoState& state;
    std::span<const LogoLayer, 5> layers;
    double cosine;
    double sine;
    double inverseScale;
};

struct Coverage {
    double accent = 0;
    double orbit = 0;
};

bool bitAt(const LogoLayer& layer, Point point) {
    const int px = qFloor(point.x * k_logoBitmapScale) - layer.x;
    const int py = qFloor(point.y * k_logoBitmapScale) - layer.y;
    if (px < 0 || py < 0 || px >= layer.width || py >= layer.height)
        return false;
    const auto rowBytes = static_cast<size_t>((layer.width + 7) / 8);
    const auto byte = layer.bits[static_cast<size_t>(py) * rowBytes + static_cast<size_t>(px / 8)];
    return (byte & (0x80U >> (static_cast<unsigned>(px) % 8U))) != 0;
}

Coverage sampleAt(const Frame& frame, Point offset) {
    const auto& state = frame.state;
    const auto& layers = frame.layers;
    const Point point = {
        .x = (offset.x * frame.cosine - offset.y * frame.sine) * frame.inverseScale + k_centreX,
        .y = (offset.x * frame.sine + offset.y * frame.cosine) * frame.inverseScale + k_centreY,
    };

    Coverage coverage;
    if (bitAt(layers[0], point))
        coverage.accent = state.opacity;
    if (bitAt(layers[1], point))
        coverage.orbit = state.opacity;

    for (size_t i = 0; i < state.stars.size(); i++) {
        const auto& star = state.stars[i];
        if (star.scale <= 0)
            continue;
        const Point centre = k_starCentres[i];
        const Point local = {
            .x = centre.x + (point.x - centre.x) / star.scale,
            .y = centre.y + (point.y - star.yOffset - centre.y) / star.scale,
        };
        if (bitAt(layers[i + 2], local))
            coverage.accent = std::max(coverage.accent, star.opacity * state.opacity);
    }
    return coverage;
}

LogoCell cellAt(const Frame& frame, const LogoViewport& viewport, int col, int row) {
    const auto& state = frame.state;
    double accentSum = 0;
    double orbitSum = 0;
    double total = 0;
    for (int j = 0; j < k_samplesY; j++) {
        for (int i = 0; i < k_samplesX; i++) {
            const int k = j * k_samplesX + i;
            const double blurX = ((k + 0.5) / k_sampleCount - 0.5) * 2 * state.blur * k_blurRadius;
            const double blurY =
                (((k * 5) % k_sampleCount + 0.5) / k_sampleCount - 0.5) * 2 * state.blur * k_blurRadius;
            const Point offset = {
                .x = (col + (i + 0.5) / k_samplesX - viewport.centreCol) * viewport.pitch + blurX,
                .y = (row + (j + 0.5) / k_samplesY - viewport.centreRow) * 2 * viewport.pitch + blurY,
            };
            const auto coverage = sampleAt(frame, offset);
            accentSum += coverage.accent;
            orbitSum += coverage.orbit;
            total += std::max(coverage.accent, coverage.orbit);
        }
    }

    const double mean = total / k_sampleCount;
    const auto glyphIndex = std::min(static_cast<int>(k_ramp.size()) - 1, static_cast<int>(mean * k_ramp.size()));
    return { .glyph = k_ramp[static_cast<size_t>(glyphIndex)], .accent = mean > 0 && accentSum >= orbitSum };
}

} // namespace

LogoFrame::LogoFrame(int cols, int rows)
    : m_cols(cols)
    , m_rows(rows)
    , m_cells(static_cast<size_t>(cols) * static_cast<size_t>(rows)) {}

int LogoFrame::cols() const {
    return m_cols;
}

int LogoFrame::rows() const {
    return m_rows;
}

const LogoCell& LogoFrame::at(int col, int row) const {
    return m_cells[index(col, row)];
}

LogoCell& LogoFrame::at(int col, int row) {
    return m_cells[index(col, row)];
}

size_t LogoFrame::index(int col, int row) const {
    return static_cast<size_t>(row) * static_cast<size_t>(m_cols) + static_cast<size_t>(col);
}

LogoFrame rasterise(const LogoState& state, const LogoViewport& viewport) {
    LogoFrame frame(viewport.cols, viewport.rows);
    if (state.scale <= 0)
        return frame;

    const double radians = qDegreesToRadians(-state.rotation);
    const Frame perFrame = {
        .state = state,
        .layers = logoLayers(),
        .cosine = qCos(radians),
        .sine = qSin(radians),
        .inverseScale = 1 / state.scale,
    };
    const double cellDiagonal = std::hypot(1.0, 2.0) * viewport.pitch;
    const double reach = std::hypot(k_logoWidth, k_logoHeight) / 2 * state.scale + state.blur * k_blurRadius +
                         k_idleMargin + cellDiagonal;

    for (int row = 0; row < viewport.rows; row++) {
        for (int col = 0; col < viewport.cols; col++) {
            const double dx = (col + 0.5 - viewport.centreCol) * viewport.pitch;
            const double dy = (row + 0.5 - viewport.centreRow) * 2 * viewport.pitch;
            if (std::hypot(dx, dy) > reach)
                continue;
            frame.at(col, row) = cellAt(perFrame, viewport, col, row);
        }
    }
    return frame;
}

} // namespace caelestia::cli::tui
