#pragma once

#include <qeventloop.h>
#include <qfuture.h>
#include <qfuturewatcher.h>
#include <qtextstream.h>
#include <qtimer.h>

#include "common/output.hpp"

namespace caelestia::cli::common {

template <typename T> T await(QFuture<T> future) {
    if (!future.isFinished()) {
        QEventLoop loop;
        QFutureWatcher<T> watcher;
        QObject::connect(&watcher, &QFutureWatcherBase::finished, &loop, &QEventLoop::quit);
        watcher.setFuture(future);
        loop.exec();
    }
    return future.takeResult();
}

template <typename T> T awaitWithMessage(QFuture<T> future, bool interactive, const QString& message) {
    output::log(message);

    if (!interactive)
        return await(future);

    if (future.isFinished())
        return future.takeResult();

    using Qt::StringLiterals::operator""_s;

    QEventLoop loop;
    QFutureWatcher<T> watcher;
    QTimer timer;
    size_t frame = 0;
    constexpr char k_spinner[] = "|/-\\";

    QObject::connect(&watcher, &QFutureWatcherBase::finished, &loop, &QEventLoop::quit);
    QObject::connect(&timer, &QTimer::timeout, [&] {
        QTextStream(stdout) << u"\033[A\r\033[2K"_s; // Move cursor up, go to start and clear line
        output::log(u"%1 %2"_s.arg(message, k_spinner[frame++ % 4]));
    });

    watcher.setFuture(future);
    timer.start(100);
    loop.exec();
    timer.stop();

    QTextStream(stdout) << u"\033[A\r\033[2K"_s;
    output::log(message);

    return future.takeResult();
}

} // namespace caelestia::cli::common
