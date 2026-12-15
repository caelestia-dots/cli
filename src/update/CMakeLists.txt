add_library(caelestia-update STATIC
    updatenode.cpp
    updateimpl.cpp
)
add_include(caelestia-update)
target_link_libraries(caelestia-update PUBLIC caelestia-parser PRIVATE caelestia-common caelestia-tui caelestia::caelestia)
