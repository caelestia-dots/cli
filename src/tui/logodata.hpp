#pragma once

#include <qtypes.h>

#include <span>

namespace caelestia::cli::tui {

inline constexpr int k_logoBitmapScale = 2;
inline constexpr double k_logoWidth = 128;
inline constexpr double k_logoHeight = 90.38;

struct LogoLayer {
    int x;
    int y;
    int width;
    int height;
    std::span<const quint8> bits;
    bool accent;
};

[[nodiscard]] std::span<const LogoLayer, 5> logoLayers();

} // namespace caelestia::cli::tui
