#pragma once

#include <qeventloop.h>
#include <qfuture.h>
#include <qfuturewatcher.h>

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

} // namespace caelestia::cli::common
