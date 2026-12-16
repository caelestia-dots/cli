add_library(caelestia-common STATIC
    ansi.hpp
    apps.cpp
    dots.cpp
    error.cpp
    future.hpp
    notify.cpp
    output.cpp
    target.hpp
)
add_include(caelestia-common)
target_link_libraries(caelestia-common PUBLIC caelestia-parser caelestia::caelestia Qt::Core Qt::DBus)
