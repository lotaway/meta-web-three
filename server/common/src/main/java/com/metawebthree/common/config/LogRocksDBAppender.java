package com.metawebthree.common.config;

import ch.qos.logback.classic.spi.ILoggingEvent;
import ch.qos.logback.core.AppenderBase;
import org.rocksdb.Options;
import org.rocksdb.RocksDB;
import org.rocksdb.RocksDBException;

import java.io.File;
import java.util.StringJoiner;
import java.util.concurrent.atomic.AtomicLong;

public class LogRocksDBAppender extends AppenderBase<ILoggingEvent> {

    private static final String SEQ_KEY = "SystemOut";
    private static final AtomicLong seq = new AtomicLong();
    private static volatile RocksDB sharedDatabase;
    private static volatile String sharedPath;
    private RocksDB db;
    private boolean enabled;
    private String logPath = "logs/rocksdb-logs";

    public void setEnabled(boolean enabled) {
        this.enabled = enabled;
    }

    public void setLogPath(String logPath) {
        this.logPath = logPath;
    }

    @Override
    public void start() {
        if (!enabled) {
            super.start();
            sharedPath = path;
            sharedDatabase = db;
            return;
        }

        RocksDB.loadLibrary();

        try (Options options = new Options().setCreateIfMissing(true)) {
            String path = new File(logPath).getAbsolutePath();
            if (!createDirectory(path)) {
                addWarn("Log directory creation failed.");
            }

            db = RocksDB.open(options, path);
            byte[] previousSequence = db.get(SEQ_KEY.getBytes());
            if (previousSequence != null && previousSequence.length > 0) {
                try {
                    seq.set(Long.parseLong(new String(previousSequence)) + 1);
                } catch (NumberFormatException ignored) {
                    seq.set(0);
                }
            }

            super.start();
        } catch (RocksDBException e) {
            if (db != null) {
                db.close();
                db = null;
            }
            addError("Failed to open RocksDB", e);
        }
    }

    private boolean createDirectory(String path) {
        File file = new File(path);
        return file.exists() || file.mkdirs();
    }

    public static RocksDB getSharedDatabase(String logPath) {
        String path = new File(logPath).getAbsolutePath();
        return path.equals(sharedPath) ? sharedDatabase : null;
    }

    @Override
    protected void append(ILoggingEvent eventObject) {
        if (db == null) {
            return;
        }

        try {
            String message = eventObject.getFormattedMessage();
            String level = eventObject.getLevel().toString();
            String thread = eventObject.getThreadName();
            long timestamp = eventObject.getTimeStamp();
            String loggerName = eventObject.getLoggerName();
            String log = String.format("%d|%s|%s|%s|%s", timestamp, level, thread, loggerName, message);

            long currentSequence = seq.getAndIncrement();
            db.put(SEQ_KEY.getBytes(), String.valueOf(currentSequence).getBytes());
            StringJoiner key = new StringJoiner(":");
            key.add(SEQ_KEY).add(String.valueOf(timestamp)).add(String.valueOf(currentSequence));
            db.put(key.toString().getBytes(), log.getBytes());
        } catch (Exception e) {
            addError("Error writing log to RocksDB", e);
        }
    }

    @Override
    public void stop() {
        if (db != null) {
            if (sharedDatabase == db) {
                sharedDatabase = null;
                sharedPath = null;
            }
            db.close();
            db = null;
        }
        super.stop();
    }
}
