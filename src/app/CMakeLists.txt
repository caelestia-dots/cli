add_library(caelestia-app STATIC
    appnode.cpp
    appimpl.cpp
)
add_include(caelestia-app)
target_link_libraries(caelestia-app PUBLIC caelestia-parser PRIVATE caelestia-common caelestia::caelestia)
