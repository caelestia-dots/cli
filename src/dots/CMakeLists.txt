add_library(caelestia-dots STATIC
    context.cpp
    dotsnode.cpp
    dotsimpl.cpp
    flatpak.cpp
)
add_include(caelestia-dots)
target_link_libraries(caelestia-dots PUBLIC caelestia-parser PRIVATE caelestia-common caelestia-tui caelestia::caelestia)
