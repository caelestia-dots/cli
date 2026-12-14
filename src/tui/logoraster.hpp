#pragma once

#include <cstddef>
#include <vector>

#include "tui/splashtimeline.hpp"

namespace caelestia::cli::tui {

inline constexpr double k_logoRestPitch = 128.0 / 46;

struct LogoCell {
    char glyph = ' ';
    bool accent = false;
};

struct LogoViewport {
    int cols;
    int rows;
    double centreCol;
    double centreRow;
    double pitch;
};

class LogoFrame {
public:
    LogoFrame(int cols, int rows);

    [[nodiscard]] int cols() const;
    [[nodiscard]] int rows() const;
    [[nodiscard]] const LogoCell& at(int col, int row) const;
    [[nodiscard]] LogoCell& at(int col, int row);

private:
    [[nodiscard]] size_t index(int col, int row) const;

    int m_cols;
    int m_rows;
    std::vector<LogoCell> m_cells;
};

[[nodiscard]] LogoFrame rasterise(const LogoState& state, const LogoViewport& viewport);

} // namespace caelestia::cli::tui
