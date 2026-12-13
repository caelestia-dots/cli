add_library(caelestia-tui STATIC
    configuremodel.cpp
    reviewmodel.cpp
    theme.cpp
)
add_include(caelestia-tui)
target_link_libraries(caelestia-tui PUBLIC caelestia::caelestia ftxui::component ftxui::dom ftxui::screen Qt::Core)
