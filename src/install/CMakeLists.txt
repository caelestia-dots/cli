add_library(caelestia-install STATIC
    installnode.cpp
    installimpl.cpp
)
add_include(caelestia-install)
target_link_libraries(caelestia-install PUBLIC caelestia-parser PRIVATE caelestia-common caelestia-tui caelestia::caelestia)
