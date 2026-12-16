#pragma once

#include <qbytearray.h>
#include <qdir.h>
#include <qfile.h>
#include <qfileinfo.h>
#include <qhash.h>
#include <qprocess.h>
#include <qstring.h>
#include <qstringlist.h>
#include <qtemporarydir.h>
#include <qtest.h>

#include <tuple>

using Qt::StringLiterals::operator""_s;

struct FixtureRepo {
    QTemporaryDir root;
    QString remote;
    QString work;

    FixtureRepo()
        : remote(root.filePath(u"remote"_s))
        , work(root.filePath(u"work"_s)) {
        if (!root.isValid())
            qFatal("fixture: temporary dir");
        qputenv("GIT_CONFIG_GLOBAL", "/dev/null");
        qputenv("GIT_CONFIG_SYSTEM", "/dev/null");
        qputenv("GIT_AUTHOR_NAME", "Fixture");
        qputenv("GIT_AUTHOR_EMAIL", "fixture@example.com");
        qputenv("GIT_COMMITTER_NAME", "Fixture");
        qputenv("GIT_COMMITTER_EMAIL", "fixture@example.com");
        qputenv("HOME", root.path().toUtf8());
        qunsetenv("GIT_DIR");
        qunsetenv("GIT_WORK_TREE");
        qunsetenv("GIT_INDEX_FILE");
        exec({ u"init"_s, u"--bare"_s, u"-b"_s, u"main"_s, remote });
        exec({ u"init"_s, u"-b"_s, u"main"_s, work });
        exec({ u"-C"_s, work, u"remote"_s, u"add"_s, u"origin"_s, remote });
    }

    QString commit(const QHash<QString, QByteArray>& files, const QString& message, const QString& branch = u"main"_s) {
        const bool onRemote = !output({ u"-C"_s, work, u"ls-remote"_s, u"--heads"_s, u"origin"_s, branch }).isEmpty();
        if (onRemote) {
            exec({ u"-C"_s, work, u"fetch"_s, u"origin"_s, branch });
            exec({ u"-C"_s, work, u"checkout"_s, u"-B"_s, branch, u"origin/"_s + branch });
        } else {
            exec({ u"-C"_s, work, u"checkout"_s, u"-B"_s, branch });
        }

        for (auto it = files.begin(); it != files.end(); ++it) {
            const auto path = QDir(work).filePath(it.key());
            if (it.value().isNull()) {
                QFile::remove(path);
                continue;
            }
            QDir().mkpath(QFileInfo(path).absolutePath());
            QFile file(path);
            if (!file.open(QIODevice::WriteOnly))
                qFatal("fixture: cannot write %s", qPrintable(path));
            file.write(it.value());
        }
        exec({ u"-C"_s, work, u"add"_s, u"-A"_s });
        exec({ u"-C"_s, work, u"commit"_s, u"--allow-empty"_s, u"-m"_s, message });
        exec({ u"-C"_s, work, u"push"_s, u"origin"_s, u"HEAD:refs/heads/"_s + branch });
        return QString::fromUtf8(output({ u"-C"_s, work, u"rev-parse"_s, u"HEAD"_s })).trimmed();
    }

private:
    void exec(const QStringList& args) const { std::ignore = output(args); }

    [[nodiscard]] QByteArray output(const QStringList& args) const {
        QProcess process;
        process.setStandardInputFile(QProcess::nullDevice());
        process.start(u"git"_s, args);
        if (!process.waitForFinished(60000) || process.exitStatus() != QProcess::NormalExit || process.exitCode() != 0)
            qFatal(
                "fixture: git %s failed: %s", qPrintable(args.join(u' ')), process.readAllStandardError().constData());
        return process.readAllStandardOutput();
    }
};
