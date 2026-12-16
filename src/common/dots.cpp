#include "dots.hpp"

#include <qcoreapplication.h>
#include <qeventloop.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "output.hpp"

namespace caelestia::cli::common {

dots::Manifest manifestAt(const dots::Source& source, const QString& revision) {
    return dots::parseManifest(source.textAt(revision, dots::k_manifestFile.toString()));
}

LegacyMigration migrateLegacy(const dots::legacy::Install& install) {
    dots::Source source(install.source);
    source.ensure();
    const auto manifest = manifestAt(source, source.tip());
    return {
        .config = dots::legacy::migrateConfig(install, manifest),
        .state = dots::legacy::migrateState(install),
    };
}

packages::Backend* firstBackend(packages::Mode mode) {
    const auto available = packages::backends(mode, QCoreApplication::instance());
    return available.isEmpty() ? nullptr : available.first();
}

QStringList appKeys(const dots::Manifest& manifest) {
    QStringList keys;
    for (const auto& group : manifest.groups) {
        if (!group.app.isEmpty())
            keys << group.app;
    }
    return keys;
}

QHash<QString, QStringList> appChanges(const dots::Manifest& manifest, const dots::Config& config,
    const QHash<QString, QStringList>& current, const QHash<QString, QStringList>& chosen) {
    auto out = manifest.appDefaults(config, current);
    for (auto it = chosen.cbegin(); it != chosen.cend(); ++it)
        out.insert(it.key(), it.value());
    out.removeIf([&current](const auto& entry) {
        return current.value(entry.key()) == entry.value();
    });
    return out;
}

void waitFor(const std::unique_ptr<packages::Transaction>& transaction) {
    QEventLoop loop;
    QObject::connect(transaction.get(), &packages::Transaction::outputLine, &loop, &output::info);
    QObject::connect(transaction.get(), &packages::Transaction::finished, &loop, &QEventLoop::quit);
    if (transaction->running())
        loop.exec();
    if (!transaction->succeeded())
        throw std::runtime_error(transaction->output().join(u'\n').toStdString());
}

void overwriteConflicts(dots::Plan& plan, const QStringList& overwrite) {
    const auto split = std::ranges::stable_partition(plan.conflicts, [&overwrite](const dots::FileChange& change) {
        return !overwrite.contains(change.dest);
    });
    plan.place.append(QList<dots::FileChange>(split.begin(), split.end()));
    plan.conflicts.erase(split.begin(), split.end());
}

void runApplier(dots::Plan plan, const std::shared_ptr<dots::Source>& source, const dots::State& state,
    packages::Backend* backend, packages::Mode mode, dots::Applier::Phase phase) {
    auto* applier = new dots::Applier(std::move(plan), source, state, backend, mode, phase);

    QEventLoop loop;
    bool done = false;
    bool ok = false;
    QString error;
    QObject::connect(applier, &dots::Applier::stepStarted, &loop, &output::log);
    QObject::connect(applier, &dots::Applier::message, &loop, &output::info);
    QObject::connect(applier, &dots::Applier::finished, &loop, [&](bool finishedOk, const QString& finishedError) {
        done = true;
        ok = finishedOk;
        error = finishedError;
        loop.quit();
    });

    applier->start();
    if (!done)
        loop.exec();
    applier->deleteLater();

    if (!ok)
        throw std::runtime_error(error.toStdString());
}

} // namespace caelestia::cli::common
