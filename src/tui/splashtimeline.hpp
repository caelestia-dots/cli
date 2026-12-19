#pragma once

#include <qtypes.h>

#include <array>
#include <chrono>

namespace caelestia::cli::tui {

using Millis = std::chrono::milliseconds;

inline constexpr int k_wordmarkLetters = 9;
inline constexpr Millis k_promptStart{ 2700 };
inline constexpr Millis k_exitDuration{ 300 };

struct StarState {
    double opacity = 0;
    double scale = 0;
    double yOffset = 0;
};

struct LogoState {
    double rotation = 0;
    double scale = 0;
    double opacity = 0;
    double blur = 1;
    std::array<StarState, 3> stars;
};

enum class Prompt : quint8 {
    Hidden,
    Dim,
    Bright
};

[[nodiscard]] LogoState logoStateAt(Millis elapsed);
[[nodiscard]] int wordmarkLettersAt(Millis elapsed);
[[nodiscard]] Prompt promptAt(Millis elapsed);
[[nodiscard]] LogoState logoExitState(const LogoState& from, Millis sinceExit);
[[nodiscard]] int wordmarkExitLetters(int from, Millis sinceExit);

} // namespace caelestia::cli::tui
