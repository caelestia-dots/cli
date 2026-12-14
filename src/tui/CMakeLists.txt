add_library(caelestia-tui STATIC
    configuremodel.cpp
    configureview.cpp
    flow.cpp
    greeting.cpp
    intro.cpp
    logodata.cpp
    logoraster.cpp
    reviewmodel.cpp
    reviewview.cpp
    splash.cpp
    splashtimeline.cpp
    theme.cpp
)
add_include(caelestia-tui)
target_link_libraries(caelestia-tui PUBLIC caelestia::caelestia caelestia-parser ftxui::component ftxui::dom ftxui::screen Qt::Core)

if(CAELESTIA_DEV_COMMANDS)
    target_sources(caelestia-tui PRIVATE demo.cpp)
    target_compile_definitions(caelestia-tui PUBLIC CAELESTIA_DEV_COMMANDS)
endif()
