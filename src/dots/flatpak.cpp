#include "flatpak.hpp"

#include <qbytearray.h>
#include <qeventloop.h>
#include <qhash.h>
#include <qjsonarray.h>
#include <qjsondocument.h>
#include <qjsonobject.h>
#include <qprocess.h>
#include <qstandardpaths.h>

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "common/output.hpp"

namespace caelestia::cli::dots::flatpak {

using Qt::StringLiterals::operator""_s;
namespace output = common::output;

namespace {

constexpr std::array<std::pair<QStringView, QStringView>, 2> k_installations = { {
    { u"system", u"--system" },
    { u"user", u"--user" },
} };

struct ProcessResult {
    bool started = false;
    int exitCode = -1;
    QString out;
    QString err;
};

ProcessResult run(const QStringList& args) {
    QProcess process;
    process.start(u"flatpak"_s, args, QIODevice::ReadOnly);
    if (!process.waitForStarted()) {
        return { .err = process.errorString() };
    }
    if (!process.waitForFinished(-1)) {
        process.kill();
        process.waitForFinished();
        return { .started = true, .err = process.errorString() };
    }
    return {
        .started = true,
        .exitCode = process.exitCode(),
        .out = QString::fromUtf8(process.readAllStandardOutput()),
        .err = QString::fromUtf8(process.readAllStandardError()),
    };
}

QString failure(const QString& action, const ProcessResult& result) {
    auto detail = result.err.trimmed();
    if (detail.isEmpty())
        detail = result.out.trimmed();
    if (detail.isEmpty())
        return u"Flatpak %1 failed"_s.arg(action);
    return u"Flatpak %1 failed: %2"_s.arg(action, detail);
}

std::optional<QJsonArray> parseArray(const ProcessResult& result) {
    QJsonParseError error;
    const auto doc = QJsonDocument::fromJson(result.out.toUtf8(), &error);
    if (error.error != QJsonParseError::NoError || !doc.isArray())
        return std::nullopt;
    return doc.array();
}

QString refKey(const QString& application, const QString& branch) {
    return application + u'\n' + branch;
}

QHash<QString, QString> installedVersions(const QJsonArray& installed) {
    QHash<QString, QString> versions;
    for (const auto& entry : installed) {
        const auto object = entry.toObject();
        const auto application = object.value(u"application_id"_s).toString();
        if (application.isEmpty())
            continue;
        versions.insert(
            refKey(application, object.value(u"branch"_s).toString()), object.value(u"version"_s).toString());
    }
    return versions;
}

void runUpgrade(packages::Mode mode, const QStringList& args) {
    QProcess process;
    QStringList lines;
    QByteArray pending;
    const bool interactive = mode == packages::Mode::Terminal;

    if (interactive) {
        process.setProcessChannelMode(QProcess::ForwardedChannels);
        process.setInputChannelMode(QProcess::ForwardedInputChannel);
    } else {
        process.setProcessChannelMode(QProcess::MergedChannels);
        process.setStandardInputFile(QProcess::nullDevice());
    }

    const auto flush = [&] {
        while (true) {
            const auto newline = pending.indexOf('\n');
            if (newline < 0)
                break;
            auto line = pending.left(newline);
            if (line.endsWith('\r'))
                line.chop(1);
            pending.remove(0, newline + 1);
            if (!interactive && !line.isEmpty()) {
                const auto text = QString::fromUtf8(line);
                lines << text;
                output::info(text);
            }
        }
    };

    QEventLoop loop;
    bool done = false;
    QObject::connect(&process, &QProcess::readyReadStandardOutput, &loop, [&] {
        pending += process.readAllStandardOutput();
        flush();
    });
    QObject::connect(&process, &QProcess::finished, &loop, [&] {
        pending += process.readAllStandardOutput();
        flush();
        if (!pending.isEmpty()) {
            auto last = pending;
            if (last.endsWith('\r'))
                last.chop(1);
            if (!last.isEmpty()) {
                const auto text = QString::fromUtf8(last);
                if (!interactive) {
                    lines << text;
                    output::info(text);
                }
            }
            pending.clear();
        }
        done = true;
        loop.quit();
    });
    QObject::connect(&process, &QProcess::errorOccurred, &loop, [&](QProcess::ProcessError) {
        if (process.state() == QProcess::NotRunning) {
            done = true;
            loop.quit();
        }
    });

    process.start(u"flatpak"_s, args);
    if (!process.waitForStarted()) {
        throw std::runtime_error(u"Flatpak upgrade failed: %1"_s.arg(process.errorString()).toStdString());
    }
    if (!done)
        loop.exec();

    if (process.exitStatus() != QProcess::NormalExit || process.exitCode() != 0) {
        if (!lines.isEmpty())
            throw std::runtime_error(lines.join(u'\n').toStdString());
        throw std::runtime_error(u"Flatpak upgrade failed (exit code %1)"_s.arg(process.exitCode()).toStdString());
    }
}

} // namespace

bool available() {
    return !QStandardPaths::findExecutable(u"flatpak"_s).isEmpty();
}

UpdateCheck check() {
    UpdateCheck check;

    for (const auto& [installation, flag] : k_installations) {
        const auto listResult = run({ u"list"_s, u"--json"_s, flag.toString() });
        if (!listResult.started || listResult.exitCode != 0) {
            check.warnings << failure(u"package list"_s, listResult);
            continue;
        }

        const auto installed = parseArray(listResult);
        if (!installed) {
            check.warnings << u"Flatpak package list returned invalid JSON"_s;
            continue;
        }
        if (installed->isEmpty())
            continue;

        const auto updatesResult = run({ u"remote-ls"_s, u"--updates"_s, u"--json"_s, flag.toString() });
        if (!updatesResult.started || updatesResult.exitCode != 0) {
            check.warnings << failure(u"update check"_s, updatesResult);
            continue;
        }

        const auto availableUpdates = parseArray(updatesResult);
        if (!availableUpdates) {
            check.warnings << u"Flatpak update check returned invalid JSON"_s;
            continue;
        }

        const auto versions = installedVersions(*installed);
        for (const auto& entry : *availableUpdates) {
            const auto object = entry.toObject();
            const auto application = object.value(u"application_id"_s).toString();
            if (application.isEmpty())
                continue;

            const auto branch = object.value(u"branch"_s).toString();
            check.updates << Update{
                .application = application,
                .version = versions.value(refKey(application, branch)),
                .newVersion = object.value(u"version"_s).toString(),
                .installation = installation.toString(),
            };
        }
    }

    std::ranges::sort(check.updates, {}, [](const Update& update) {
        return std::tie(update.application, update.installation);
    });
    return check;
}

void upgrade(packages::Mode mode, const QStringList& installations) {
    QStringList seen;
    for (const auto& installation : installations) {
        if (seen.contains(installation))
            continue;
        seen << installation;

        const auto known = std::ranges::find_if(k_installations, [&installation](const auto& entry) {
            return entry.first == installation;
        });
        if (known == k_installations.end())
            throw std::invalid_argument(u"Unknown Flatpak installation: %1"_s.arg(installation).toStdString());

        QStringList args{ u"update"_s, known->second.toString() };
        if (mode != packages::Mode::Terminal)
            args << u"-y"_s;
        if (mode == packages::Mode::Unattended)
            args << u"--noninteractive"_s;
        runUpgrade(mode, args);
    }
}

} // namespace caelestia::cli::dots::flatpak
