#include "tui/flow.hpp"

#include <qbytearray.h>
#include <qstring.h>
#include <qstringlist.h>

#include <ftxui/component/app.hpp>
#include <ftxui/component/component.hpp>
#include <ftxui/component/component_base.hpp>
#include <ftxui/component/loop.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/terminal.hpp>
#include <poll.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "tui/configuremodel.hpp"
#include "tui/configureview.hpp"
#include "tui/greeting.hpp"
#include "tui/reviewmodel.hpp"
#include "tui/reviewview.hpp"
#include "tui/splash.hpp"
#include "tui/theme.hpp"

using Qt::StringLiterals::operator""_s;

namespace caelestia::cli::tui {

namespace {

constexpr int k_minWidth = 60;
constexpr int k_minHeight = 12;

struct Prompt {
    std::string title;
    QStringList lines;
    Hints keys;
    std::function<void()> accept;
};

class Flow {
public:
    Flow(const FlowOptions& options, Theme theme, ftxui::App& app)
        : m_options(options)
        , m_theme(std::move(theme))
        , m_app(app)
        , m_configure(*options.manifest, options.config, options.newMembers, options.currentApps) {
        m_configureView = configureView(m_configure, m_theme,
            {
                .title = m_options.title,
                .review =
                    [this] {
                        m_loadingReview = true;
                    },
                .abort =
                    [this] {
                        abort();
                    },
            });
        const auto begin = [this] {
            advanceIntro();
        };
        const auto quit = [this] {
            m_app.Exit();
        };
        if (m_options.splash) {
            SplashActions actions{
                // the splash finishes from OnAnimation, where the host is iterating its children
                .begin =
                    [this, begin] {
                        m_app.Post([this, begin] {
                            begin();
                            m_app.PostEvent(ftxui::Event::Custom);
                        });
                    },
                .quit = quit,
                .settled =
                    [this] {
                        m_splashSettled = true;
                    },
                .exiting =
                    [this] {
                        m_splashSettled = false;
                    },
            };
            m_intro.push_back(splashView(m_theme, std::move(actions)));
        }
        if (!m_options.greeting.isEmpty())
            m_intro.push_back(greetingView(m_theme, m_options.greeting, { .begin = begin, .quit = quit }));
        if (inIntro())
            m_introHost->Add(m_intro.front());
        if (m_options.start == FlowOptions::Start::Review)
            startAtReview();
    }

    ftxui::Component root() {
        const auto render = [this] {
            if (tooSmall())
                return tooSmallNotice();
            if (inIntro())
                return m_intro.at(m_introIndex)->Render();
            auto view = current()->Render();
            if (m_loadingReview)
                return ftxui::dbox(
                    { std::move(view), popup(m_theme, "Preparing review...", {}, {}, PopupStyle::Neutral) });
            if (!m_prompt)
                return view;
            return ftxui::dbox({ std::move(view), popup(m_theme, m_prompt->title, m_prompt->lines, m_prompt->keys) });
        };
        return ftxui::CatchEvent(ftxui::Renderer(m_introHost, render), [this](const ftxui::Event& event) {
            if (tooSmall())
                return true;
            if (inIntro())
                return m_intro.at(m_introIndex)->OnEvent(event);
            if (m_loadingReview)
                return true;
            if (!m_prompt)
                return current()->OnEvent(event);
            if (event == ftxui::Event::Return)
                std::exchange(m_prompt, std::nullopt)->accept();
            else if (event == ftxui::Event::Escape)
                m_prompt.reset();
            return true;
        });
    }

    [[nodiscard]] bool idlingOnSplash() const { return inIntro() && m_splashSettled; }

    [[nodiscard]] bool loadingReview() const { return !inIntro() && m_loadingReview; }

    void enterReview() {
        m_loadingReview = false;
        m_reviewView = nullptr;
        m_input = m_options.review(m_configure.config(), m_configure.chosenApps());
        m_review.emplace(m_input);
        m_initialChoices = m_review->choices();
        m_reviewView = reviewView(*m_review, m_theme,
            {
                .title = m_options.title,
                .confirmLabel = m_options.confirmLabel,
                .confirm =
                    [this] {
                        confirm();
                    },
                .changeComponents =
                    [this] {
                        m_inReview = false;
                    },
                .abort =
                    [this] {
                        abort();
                    },
            });
        m_inReview = true;
    }

    [[nodiscard]] std::optional<FlowResult> result() const {
        if (!m_confirmed || !m_review)
            return std::nullopt;
        return FlowResult{
            .config = m_configure.config(),
            .plan = m_input.plan,
            .choices = m_review->choices(),
            .apps = m_input.appChanges,
        };
    }

private:
    const FlowOptions& m_options;
    Theme m_theme;
    ftxui::App& m_app;
    ConfigureModel m_configure;
    ReviewInput m_input;
    std::optional<ReviewModel> m_review;
    ftxui::Component m_configureView;
    ftxui::Component m_reviewView;
    // only the shown intro screen is attached, so a passed splash stops animating
    ftxui::Component m_introHost = std::make_shared<ftxui::ComponentBase>();
    std::vector<ftxui::Component> m_intro;
    size_t m_introIndex = 0;
    bool m_splashSettled = false;
    bool m_inReview = false;
    bool m_loadingReview = false;
    bool m_confirmed = false;
    std::optional<Prompt> m_prompt;
    ReviewChoices m_initialChoices;

    [[nodiscard]] bool inIntro() const { return m_introIndex < m_intro.size(); }

    void advanceIntro() {
        m_introHost->DetachAllChildren();
        m_splashSettled = false;
        m_introIndex++;
        if (inIntro())
            m_introHost->Add(m_intro.at(m_introIndex));
    }

    [[nodiscard]] static bool tooSmall() {
        const auto size = ftxui::Terminal::Size();
        return size.dimx < k_minWidth || size.dimy < k_minHeight;
    }

    [[nodiscard]] static ftxui::Element tooSmallNotice() {
        const auto size = ftxui::Terminal::Size();
        const auto dimensions = [](int width, int height) {
            return std::to_string(width) + "x" + std::to_string(height);
        };
        return ftxui::vbox({
                   ftxui::text("Terminal too small") | ftxui::bold | ftxui::color(ftxui::Color::Yellow) |
                       ftxui::hcenter,
                   ftxui::text(dimensions(size.dimx, size.dimy) + ", needs " + dimensions(k_minWidth, k_minHeight)) |
                       ftxui::dim | ftxui::hcenter,
               }) |
               ftxui::center;
    }

    [[nodiscard]] bool changed() const {
        return m_configure.config() != m_options.config || !m_configure.chosenApps().isEmpty() ||
               (m_review && m_review->choices() != m_initialChoices);
    }

    void abort() {
        if (changed())
            m_prompt = Prompt{
                .title = "Quit without applying?",
                .lines = { u"Your changes will be lost."_s },
                .keys = { { "Enter", "quit" }, { "Esc", "stay" } },
                .accept =
                    [this] {
                        m_app.Exit();
                    },
            };
        else
            m_app.Exit();
    }

    [[nodiscard]] const ftxui::Component& current() const { return m_inReview ? m_reviewView : m_configureView; }

    void confirm() {
        const auto finish = [this] {
            m_confirmed = true;
            m_app.Exit();
        };
        if (m_review && m_review->warnsBackupOverwrite())
            m_prompt = Prompt{
                .title = "Overwrite the existing backup?",
                .lines = { u"caelestia-backup.tar.zst will be replaced."_s },
                .keys = { { "Enter", "overwrite" }, { "Esc", "back" } },
                .accept = finish,
            };
        else
            finish();
    }

    void startAtReview() {
        const auto problems = m_configure.problems();
        if (problems.isEmpty()) {
            m_loadingReview = true;
            return;
        }
        m_prompt = Prompt{
            .title = "Your components need attention",
            .lines = problems,
            .keys = { { "Enter", "dismiss" } },
            .accept =
                [] {
                },
        };
    }
};

constexpr std::chrono::milliseconds k_idleFrameInterval{ 100 };

// input ends the wait early so a keypress is not held back by the idle frame rate
void waitForIdleFrame() {
    if (isatty(STDIN_FILENO) == 0) {
        std::this_thread::sleep_for(k_idleFrameInterval);
        return;
    }
    pollfd input{ .fd = STDIN_FILENO, .events = POLLIN, .revents = 0 };
    poll(&input, 1, static_cast<int>(k_idleFrameInterval.count()));
}

} // namespace

std::optional<FlowResult> runFlow(const FlowOptions& options) {
    if (options.manifest == nullptr || !options.review)
        throw std::runtime_error("runFlow needs a manifest and a review callback");

    const auto theme = themeFor(QString::fromLocal8Bit(qgetenv("TERM")));
    applyTheme(theme);

    auto app = ftxui::App::FullscreenAlternateScreen();
    Flow flow(options, theme, app);
    // OSC 22 sets the mouse pointer shape; the linux console has no pointer
    const auto pointer = [&theme](const char* shape) {
        if (theme.ascii)
            return;
        std::fputs(shape, stdout);
        std::fflush(stdout);
    };
    pointer("\033]22;default\033\\");
    ftxui::Loop loop(&app, flow.root());
    while (!loop.HasQuitted()) {
        if (flow.loadingReview()) {
            loop.RunOnce(); // draws the loading popup before the review blocks
            flow.enterReview();
            app.PostEvent(ftxui::Event::Custom);
            continue;
        }
        if (!flow.idlingOnSplash()) {
            loop.RunOnceBlocking();
            continue;
        }
        loop.RunOnce();
        if (flow.idlingOnSplash())
            waitForIdleFrame();
    }
    pointer("\033]22;\033\\");
    return flow.result();
}

} // namespace caelestia::cli::tui
