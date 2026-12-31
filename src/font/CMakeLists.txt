add_library(caelestia-font STATIC
    appliers.cpp
    fontnode.cpp
    fontimpl.cpp
)
add_include(caelestia-font)
target_link_libraries(caelestia-font PUBLIC caelestia-parser PRIVATE caelestia::caelestia)
