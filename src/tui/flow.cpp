#include "tui/flow.hpp"

#include <qbytearray.h>
#include <qstring.h>

#include <ftxui/component/app.hpp>
#include <ftxui/component/component.hpp>

#include <memory>
#include <stdexcept>

#include "tui/configuremodel.hpp"
#include "tui/configureview.hpp"
#include "tui/reviewmodel.hpp"
#include "tui/reviewview.hpp"
#include "tui/theme.hpp"

namespace caelestia::cli::tui {

namespace {

class Flow {
public:
    Flow(const FlowOptions& options, const Theme& theme, ftxui::App& app)
        : m_options(options)
        , m_theme(theme)
        , m_app(app)
        , m_configure(*options.manifest, options.config, options.newMembers) {
        m_configureView = configureView(m_configure, m_theme,
            {
                .title = m_options.title,
                .review =
                    [this] {
                        enterReview();
                    },
                .abort =
                    [this] {
                        m_app.Exit();
                    },
            });
        if (m_options.start == FlowOptions::Start::Review)
            enterReview();
    }

    ftxui::Component root() {
        return ftxui::CatchEvent(ftxui::Renderer([this] {
            return current()->Render();
        }),
            [this](const ftxui::Event& event) {
                return current()->OnEvent(event);
            });
    }

    [[nodiscard]] std::optional<FlowResult> result() const {
        if (!m_confirmed || !m_review)
            return std::nullopt;
        return FlowResult{ .config = m_configure.config(), .plan = m_input.plan, .choices = m_review->choices() };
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
    bool m_inReview = false;
    bool m_confirmed = false;

    [[nodiscard]] const ftxui::Component& current() const { return m_inReview ? m_reviewView : m_configureView; }

    void enterReview() {
        m_reviewView = nullptr;
        m_input = m_options.review(m_configure.config());
        m_review.emplace(m_input);
        m_reviewView = reviewView(*m_review, m_theme,
            {
                .title = m_options.title,
                .confirmLabel = m_options.confirmLabel,
                .confirm =
                    [this] {
                        m_confirmed = true;
                        m_app.Exit();
                    },
                .changeComponents =
                    [this] {
                        m_inReview = false;
                    },
                .abort =
                    [this] {
                        m_app.Exit();
                    },
            });
        m_inReview = true;
    }
};

} // namespace

std::optional<FlowResult> runFlow(const FlowOptions& options) {
    if (options.manifest == nullptr || !options.review)
        throw std::runtime_error("runFlow needs a manifest and a review callback");

    const auto theme = themeFor(QString::fromLocal8Bit(qgetenv("TERM")));
    applyTheme(theme);

    auto app = ftxui::App::FullscreenAlternateScreen();
    app.TrackMouse(false);
    Flow flow(options, theme, app);
    app.Loop(flow.root());
    return flow.result();
}

} // namespace caelestia::cli::tui
