#pragma once

#include <qflags.h>
#include <qstring.h>
#include <qstringlist.h>

#include <unistd.h>

#include <cstdlib>
#include <utility>

namespace caelestia::cli::common::ansi {

enum Code : quint16 {
    Reset = 0,
    Bold = 1u << 0u,
    Dim = 1u << 1u,
    Italic = 1u << 2u,
    Underline = 1u << 3u,
    Black = 1u << 4u,
    Red = 1u << 5u,
    Green = 1u << 6u,
    Yellow = 1u << 7u,
    Blue = 1u << 8u,
    Magenta = 1u << 9u,
    Cyan = 1u << 10u,
    White = 1u << 11u,
};
Q_DECLARE_FLAGS(Codes, Code)
Q_DECLARE_OPERATORS_FOR_FLAGS(Codes)

inline QString sequence(Codes codes) {
    using Qt::StringLiterals::operator""_s;

    static constexpr std::pair<Code, int> k_sgr[] = {
        { Bold, 1 },
        { Dim, 2 },
        { Italic, 3 },
        { Underline, 4 },
        { Black, 30 },
        { Red, 31 },
        { Green, 32 },
        { Yellow, 33 },
        { Blue, 34 },
        { Magenta, 35 },
        { Cyan, 36 },
        { White, 37 },
    };

    QStringList parts;
    for (const auto& [code, sgr] : k_sgr)
        if (codes.testFlag(code))
            parts << QString::number(sgr);
    if (parts.isEmpty())
        parts << u"0"_s;
    return u"\033["_s + parts.join(u';') + u'm';
}

inline bool colourSupported() {
    static const bool k_supported = [] {
        if (std::getenv("NO_COLOUR") != nullptr)
            return false;
        if (std::getenv("FORCE_COLOUR") != nullptr)
            return true;
        return isatty(STDOUT_FILENO) == 1;
    }();
    return k_supported;
}

inline QString styled(Codes codes, const QString& text) {
    if (!codes || text.isEmpty() || !colourSupported())
        return text;
    return sequence(codes) + text + sequence(Reset);
}

} // namespace caelestia::cli::common::ansi
