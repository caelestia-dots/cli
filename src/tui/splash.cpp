#include "tui/splash.hpp"

#include <ftxui/component/animation.hpp>
#include <ftxui/component/component_base.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/dom/node.hpp>
#include <ftxui/screen/screen.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "tui/intro.hpp"
#include "tui/logodata.hpp"
#include "tui/logoraster.hpp"
#include "tui/splashtimeline.hpp"

namespace caelestia::cli::tui {

namespace {

constexpr std::array<std::string_view, 5> k_wordmark = {
    R"(   ______           __          __  _)",
    R"(  / ____/___ ____  / /__  _____/ /_(_)___ _)",
    R"( / /   / __ `/ _ \/ / _ \/ ___/ __/ / __ `/)",
    R"(/ /___/ /_/ /  __/ /  __(__  ) /_/ / /_/ /)",
    R"(\____/\__,_/\___/_/\___/____/\__/_/\__,_/)",
};
constexpr int k_wordmarkRows = 5;
constexpr int k_wordmarkWidth = [] {
    size_t widest = 0;
    for (const auto row : k_wordmark)
        widest = std::max(widest, row.size());
    return static_cast<int>(widest);
}();
constexpr std::array<std::array<int, k_wordmarkRows>, k_wordmarkLetters> k_revealedColumns = {
    {
        { 0, 0, 0, 0, 0 },
        { 9, 9, 4, 6, 6 },
        { 9, 14, 14, 13, 12 },
        { 9, 17, 18, 18, 17 },
        { 22, 22, 21, 20, 19 },
        { 22, 24, 25, 25, 24 },
        { 22, 31, 31, 30, 29 },
        { 34, 35, 35, 33, 33 },
        { 37, 38, 37, 36, 35 },
    },
};
constexpr std::string_view k_promptText = "Press any key to begin";
constexpr int k_fullLogoRows = 16;
constexpr int k_fullLayoutMinRows = 20;
constexpr int k_logoGapRows = 1;
constexpr int k_textGapRows = 1;
constexpr int k_promptRows = 1;

[[nodiscard]] int revealed(int letters, int row) {
    return k_revealedColumns.at(static_cast<size_t>(letters)).at(static_cast<size_t>(row));
}

struct Layout {
    int logoRows;
    bool wordmark;
    int top;

    [[nodiscard]] int wordmarkTop() const { return top + logoRows + k_logoGapRows; }

    [[nodiscard]] int promptRow() const {
        return wordmark ? wordmarkTop() + k_wordmarkRows + k_textGapRows : wordmarkTop();
    }
};

[[nodiscard]] Layout layoutFor(int rows) {
    const auto wordmark = rows >= k_fullLayoutMinRows;
    const auto logoRows = std::max(1, wordmark ? std::min(k_fullLogoRows, rows - 8) : rows - 2);
    const auto block = logoRows + k_logoGapRows + (wordmark ? k_wordmarkRows + k_textGapRows : 0) + k_promptRows;
    return { .logoRows = logoRows, .wordmark = wordmark, .top = std::max(0, (rows - block) / 2) };
}

struct SplashFrame {
    LogoState logo;
    int letters;
    Prompt prompt;
};

class SplashCanvas : public ftxui::Node {
public:
    SplashCanvas(const Theme& theme, const SplashFrame& frame)
        : m_theme(theme)
        , m_frame(frame) {}

    void ComputeRequirement() override {
        requirement_.flex_grow_x = 1;
        requirement_.flex_grow_y = 1;
    }

    void Render(ftxui::Screen& screen) override {
        const auto cols = box_.x_max - box_.x_min + 1;
        const auto rows = box_.y_max - box_.y_min + 1;
        if (cols <= 0 || rows <= 0)
            return;
        const auto layout = layoutFor(rows);
        drawLogo(screen, cols, layout);
        if (layout.wordmark)
            drawWordmark(screen, cols, layout);
        drawPrompt(screen, cols, layout);
    }

private:
    const Theme& m_theme;
    SplashFrame m_frame;

    [[nodiscard]] ftxui::Cell* pixel(ftxui::Screen& screen, int col, int row) const {
        const auto x = box_.x_min + col;
        const auto y = box_.y_min + row;
        if (col < 0 || row < 0 || x > box_.x_max || y > box_.y_max)
            return nullptr;
        return &screen.PixelAt(x, y);
    }

    void drawLogo(ftxui::Screen& screen, int cols, const Layout& layout) const {
        const auto rows = box_.y_max - box_.y_min + 1;
        const LogoViewport viewport{
            .cols = cols,
            .rows = rows,
            .centreCol = cols / 2.0,
            .centreRow = layout.top + layout.logoRows / 2.0,
            .pitch = std::max(k_logoRestPitch, k_logoHeight / (2.0 * layout.logoRows)),
        };
        const auto frame = rasterise(m_frame.logo, viewport);
        for (int row = 0; row < rows; row++) {
            for (int col = 0; col < cols; col++) {
                const auto& cell = frame.at(col, row);
                if (cell.glyph == ' ')
                    continue;
                auto* target = pixel(screen, col, row);
                if (target == nullptr)
                    continue;
                target->character.assign(1, cell.glyph);
                if (cell.accent)
                    target->foreground_color = m_theme.accent;
            }
        }
    }

    void drawWordmark(ftxui::Screen& screen, int cols, const Layout& layout) const {
        const auto letters = m_frame.letters;
        const auto left = (cols - k_wordmarkWidth) / 2;
        for (int row = 0; row < k_wordmarkRows; row++) {
            const auto text = k_wordmark.at(static_cast<size_t>(row));
            const auto shown = letters == k_wordmarkLetters ? static_cast<int>(text.size()) : revealed(letters, row);
            for (int col = 0; col < shown; col++)
                drawAccent(screen, left + col, layout.wordmarkTop() + row, text.substr(static_cast<size_t>(col), 1));
        }
    }

    void drawAccent(ftxui::Screen& screen, int col, int row, std::string_view glyph) const {
        if (auto* target = pixel(screen, col, row)) {
            target->character = glyph;
            target->foreground_color = m_theme.accent;
        }
    }

    void drawPrompt(ftxui::Screen& screen, int cols, const Layout& layout) const {
        const auto prompt = m_frame.prompt;
        if (prompt == Prompt::Hidden)
            return;
        const auto left = (cols - static_cast<int>(k_promptText.size())) / 2;
        for (int i = 0; std::cmp_less(i, k_promptText.size()); i++) {
            if (auto* target = pixel(screen, left + i, layout.promptRow())) {
                target->character = k_promptText.substr(static_cast<size_t>(i), 1);
                target->dim = prompt == Prompt::Dim;
            }
        }
    }
};

class SplashView : public ftxui::ComponentBase {
public:
    SplashView(Theme theme, SplashActions actions)
        : m_theme(std::move(theme))
        , m_actions(std::move(actions)) {}

    void OnAnimation(ftxui::animation::Params& params) override {
        m_elapsed += std::chrono::duration<double>(params.duration());
        if (m_exitStart) {
            // the first frame after the keypress also spans the idle time before it
            if (!std::exchange(m_exitTimed, true))
                m_exitStart = m_elapsed;
            if (std::chrono::round<Millis>(m_elapsed - *m_exitStart) >= k_exitDuration)
                finish();
        } else if (!m_settled && std::chrono::round<Millis>(m_elapsed) >= k_promptStart) {
            m_settled = true;
            if (m_actions.settled)
                m_actions.settled();
        }
        ftxui::animation::RequestAnimationFrame();
    }

    ftxui::Element OnRender() override {
        ftxui::animation::RequestAnimationFrame();
        return std::make_shared<SplashCanvas>(m_theme, frame());
    }

    bool OnEvent(ftxui::Event event) override {
        switch (classifyIntroInput(event)) {
        case IntroInput::Pass:
            return false;
        case IntroInput::Begin:
            if (m_exitStart)
                finish();
            else
                startExit();
            break;
        case IntroInput::Quit:
            m_actions.quit();
            break;
        case IntroInput::Ignore:
            break;
        }
        return true;
    }

private:
    using Seconds = std::chrono::duration<double>;

    Theme m_theme;
    SplashActions m_actions;
    bool m_settled = false;
    bool m_exitTimed = false;
    bool m_finished = false;
    Seconds m_elapsed{ 0 };
    std::optional<Seconds> m_exitStart;

    [[nodiscard]] SplashFrame frame() const {
        const auto shown = std::chrono::duration_cast<Millis>(m_exitStart.value_or(m_elapsed));
        const SplashFrame entered{
            .logo = logoStateAt(shown),
            .letters = wordmarkLettersAt(shown),
            .prompt = promptAt(shown),
        };
        if (!m_exitStart)
            return entered;
        const auto sinceExit = std::chrono::duration_cast<Millis>(m_elapsed - *m_exitStart);
        return {
            .logo = logoExitState(entered.logo, sinceExit),
            .letters = wordmarkExitLetters(entered.letters, sinceExit),
            .prompt = Prompt::Hidden,
        };
    }

    void startExit() {
        m_exitStart = m_elapsed;
        if (m_actions.exiting)
            m_actions.exiting();
    }

    void finish() {
        if (std::exchange(m_finished, true))
            return;
        m_actions.begin();
    }
};

} // namespace

ftxui::Component splashView(const Theme& theme, SplashActions actions) {
    return std::make_shared<SplashView>(theme, std::move(actions));
}

} // namespace caelestia::cli::tui
