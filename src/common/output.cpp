#include "output.hpp"

#include <qtextstream.h>

#include "ansi.hpp"

namespace caelestia::cli::common::output {

using Qt::StringLiterals::operator""_s;

namespace {

QString format(ansi::Codes prefixCodes, ansi::Codes codes, const QString& msg) {
    return ansi::styled(prefixCodes, u":: "_s) + ansi::styled(codes, msg);
}

} // namespace

void log(const QString& msg) {
    QTextStream(stdout) << format(ansi::Bold | ansi::Dim, ansi::Bold | ansi::Dim, msg) << u'\n';
}

void info(const QString& msg) {
    QTextStream(stdout) << format(ansi::Bold | ansi::Blue, ansi::Bold | ansi::White, msg) << u'\n';
}

void warn(const QString& msg) {
    QTextStream(stderr) << format(ansi::Bold | ansi::Yellow, ansi::Bold | ansi::Yellow, u"Warning: "_s + msg) << u'\n';
}

} // namespace caelestia::cli::common::output
