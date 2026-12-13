add_library(caelestia-tui STATIC
    theme.cpp
)
add_include(caelestia-tui)
target_link_libraries(caelestia-tui PUBLIC ftxui::component ftxui::dom ftxui::screen Qt::Core)
