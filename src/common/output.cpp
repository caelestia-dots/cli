#include "output.hpp"

#include <qtextstream.h>

#include "ansi.hpp"

namespace caelestia::cli::common::output {

using Qt::StringLiterals::operator""_s;

namespace {

QString format(ansi::Codes codes, const QString& msg) {
    return ansi::styled(codes, u":: "_s + msg);
}

} // namespace

void log(const QString& msg) {
    QTextStream(stdout) << format(ansi::Dim, msg) << u'\n';
}

void info(const QString& msg) {
    QTextStream(stdout) << format({}, msg) << u'\n';
}

void warn(const QString& msg) {
    QTextStream(stderr) << format(ansi::Yellow, u"Warning: "_s + msg) << u'\n';
}

} // namespace caelestia::cli::common::output
