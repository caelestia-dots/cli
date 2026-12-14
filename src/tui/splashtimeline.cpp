#include "tui/splashtimeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>

namespace caelestia::cli::tui {

namespace {

using Easing = double (*)(double);

constexpr int k_wordmarkStartMs = 2100;
constexpr int k_wordmarkLetterMs = 60;
constexpr int k_promptStartMs = static_cast<int>(k_promptStart.count());
constexpr int k_promptPeriodMs = 1000;
constexpr int k_idleStartMs = 2500;
constexpr int k_idleStepMs = 500;
constexpr int k_starStartMs[] = { 1100, 1250, 1400 };
constexpr int k_exitLetterMs = 20;
constexpr int k_exitStarMs = 160;
constexpr int k_exitLogoMs = static_cast<int>(k_exitDuration.count());
constexpr int k_exitFadeMs = 150;
constexpr double k_exitSpin = 360;

struct Segment {
    int durationMs;
    double target;
    Easing easing;
};

struct Idle {
    int halfPeriodMs;
    double yTarget;
    double scaleTarget;
};

constexpr Idle k_idle[] = {
    { .halfPeriodMs = 5000, .yTarget = -5, .scaleTarget = 1.08 },
    { .halfPeriodMs = 6000, .yTarget = 5, .scaleTarget = 1.12 },
    { .halfPeriodMs = 5500, .yTarget = -5, .scaleTarget = 1.08 },
};

double outCubic(double t) {
    return 1 - std::pow(1 - t, 3);
}

double outQuad(double t) {
    return 1 - std::pow(1 - t, 2);
}

double inOutQuad(double t) {
    return t < 0.5 ? 2 * t * t : 1 - std::pow(2 - 2 * t, 2) / 2;
}

double outBack(double t) {
    constexpr double k_overshoot = 1.05;
    const double u = t - 1;
    return u * u * ((k_overshoot + 1) * u + k_overshoot) + 1;
}

double evaluate(std::initializer_list<Segment> segments, double from, int elapsedMs) {
    double start = from;
    int segmentStart = 0;
    for (const auto& segment : segments) {
        if (elapsedMs < segmentStart + segment.durationMs) {
            const double t = std::max(0, elapsedMs - segmentStart) / static_cast<double>(segment.durationMs);
            return start + (segment.target - start) * segment.easing(t);
        }
        start = segment.target;
        segmentStart += segment.durationMs;
    }
    return start;
}

StarState starStateAt(std::size_t index, int elapsedMs) {
    const int sinceStart = elapsedMs - k_starStartMs[index];
    StarState star;
    star.opacity = evaluate({ { .durationMs = 700, .target = 1, .easing = inOutQuad } }, 0, sinceStart);
    star.scale = evaluate(
        {
            { .durationMs = 500, .target = 1.08, .easing = outQuad },
            { .durationMs = 400, .target = 1, .easing = inOutQuad },
        },
        0, sinceStart);

    if (elapsedMs >= k_idleStartMs) {
        const Idle& idle = k_idle[index];
        const int idleMs = (elapsedMs - k_idleStartMs) / k_idleStepMs * k_idleStepMs;
        const int phase = idleMs % (2 * idle.halfPeriodMs);
        const double fraction =
            static_cast<double>(phase < idle.halfPeriodMs ? phase : 2 * idle.halfPeriodMs - phase) / idle.halfPeriodMs;
        const double eased = inOutQuad(fraction);
        star.yOffset = idle.yTarget * eased;
        star.scale *= 1 + (idle.scaleTarget - 1) * eased;
    }
    return star;
}

} // namespace

LogoState logoStateAt(Millis elapsed) {
    const int ms = static_cast<int>(elapsed.count());
    LogoState state;
    state.rotation = evaluate(
        {
            { .durationMs = 1000, .target = 750, .easing = outCubic },
            { .durationMs = 300, .target = 713, .easing = inOutQuad },
            { .durationMs = 350, .target = 723, .easing = inOutQuad },
            { .durationMs = 250, .target = 720, .easing = outQuad },
        },
        0, ms);
    state.scale = evaluate(
        {
            { .durationMs = 1000, .target = 1.08, .easing = outCubic },
            { .durationMs = 200, .target = 0.975, .easing = inOutQuad },
            { .durationMs = 250, .target = 1, .easing = outBack },
        },
        0, ms);
    state.opacity = evaluate({ { .durationMs = 600, .target = 1, .easing = inOutQuad } }, 0, ms);
    state.blur = evaluate({ { .durationMs = 900, .target = 0, .easing = outCubic } }, 1, ms);
    for (std::size_t i = 0; i < state.stars.size(); ++i)
        state.stars[i] = starStateAt(i, ms);
    return state;
}

int wordmarkLettersAt(Millis elapsed) {
    const int ms = static_cast<int>(elapsed.count());
    return std::clamp((ms - k_wordmarkStartMs) / k_wordmarkLetterMs, 0, k_wordmarkLetters);
}

Prompt promptAt(Millis elapsed) {
    const int ms = static_cast<int>(elapsed.count());
    if (ms < k_promptStartMs)
        return Prompt::Hidden;
    return (ms - k_promptStartMs) / k_promptPeriodMs % 2 == 0 ? Prompt::Dim : Prompt::Bright;
}

LogoState logoExitState(const LogoState& from, Millis sinceExit) {
    const int ms = static_cast<int>(sinceExit.count());
    LogoState state = from;
    state.rotation =
        evaluate({ { .durationMs = k_exitLogoMs, .target = from.rotation - k_exitSpin, .easing = outCubic } },
            from.rotation, ms);
    state.scale = evaluate({ { .durationMs = k_exitLogoMs, .target = 0, .easing = outCubic } }, from.scale, ms);
    state.opacity = evaluate({ { .durationMs = k_exitFadeMs, .target = 0, .easing = inOutQuad } }, from.opacity,
        ms - (k_exitLogoMs - k_exitFadeMs));
    state.blur = evaluate({ { .durationMs = k_exitLogoMs, .target = 1, .easing = outCubic } }, from.blur, ms);
    for (auto& star : state.stars) {
        star.opacity = evaluate({ { .durationMs = k_exitStarMs, .target = 0, .easing = inOutQuad } }, star.opacity, ms);
        star.scale = evaluate({ { .durationMs = k_exitStarMs, .target = 0, .easing = outQuad } }, star.scale, ms);
    }
    return state;
}

int wordmarkExitLetters(int from, Millis sinceExit) {
    return std::max(0, from - static_cast<int>(sinceExit.count()) / k_exitLetterMs);
}

} // namespace caelestia::cli::tui
