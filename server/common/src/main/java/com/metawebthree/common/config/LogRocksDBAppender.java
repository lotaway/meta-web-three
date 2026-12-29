package com.metawebthree.common.config;

import ch.qos.logback.classic.spi.ILoggingEvent;
import ch.qos.logback.core.AppenderBase;
import org.rocksdb.Options;
import org.rocksdb.RocksDB;
import org.rocksdb.RocksDBException;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.util.StringJoiner;
import java.util.concurrent.atomic.AtomicLong;

public class LogRocksDBAppender extends AppenderBase<ILoggingEvent> {

    private static final String SEQ_KEY = "SystemOut";
    private static final AtomicLong sequence = new AtomicLong();
    private static volatile SharedDatabase sharedDatabase;
    private RocksDB database;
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
            return;
        }
        try {
            openDatabase();
            super.start();
        } catch (Exception exception) {
            closeDatabase();
            addError("Failed to start RocksDB appender", exception);
            throw new IllegalStateException("Failed to start RocksDB appender", exception);
        }
    }

    private void openDatabase() throws RocksDBException {
        RocksDB.loadLibrary();
        String absolutePath = new File(logPath).getAbsolutePath();
        ensureDirectory(absolutePath);
        try (Options options = new Options().setCreateIfMissing(true)) {
            database = RocksDB.open(options, absolutePath);
        }
        initializeSequence();
        sharedDatabase = new SharedDatabase(absolutePath, database);
    }

    private void ensureDirectory(String path) {
        File directory = new File(path);
        if (!directory.exists() && !directory.mkdirs()) {
            throw new IllegalStateException("Failed to create RocksDB log directory: " + path);
        }
        if (!directory.isDirectory()) {
            throw new IllegalStateException("RocksDB log path is not a directory: " + path);
        }
    }

    private void initializeSequence() throws RocksDBException {
        byte[] previous = database.get(bytes(SEQ_KEY));
        if (previous == null || previous.length == 0) return;
        try {
            sequence.set(Long.parseLong(new String(previous, StandardCharsets.UTF_8)) + 1);
        } catch (NumberFormatException exception) {
            throw new IllegalStateException("RocksDB log sequence is invalid", exception);
        }
    }

    public static RocksDB getSharedDatabase(String logPath) {
        SharedDatabase shared = sharedDatabase;
        String absolutePath = new File(logPath).getAbsolutePath();
        return shared != null && absolutePath.equals(shared.path()) ? shared.database() : null;
    }

    @Override
    protected void append(ILoggingEvent eventObject) {
        if (database == null) return;
        try {
            writeEvent(eventObject);
        } catch (RocksDBException exception) {
            addError("Failed to write log event to RocksDB", exception);
            throw new IllegalStateException("Failed to write log event to RocksDB", exception);
        }
    }

    private void writeEvent(ILoggingEvent event) throws RocksDBException {
        long currentSequence = sequence.getAndIncrement();
        database.put(bytes(SEQ_KEY), bytes(String.valueOf(currentSequence)));
        database.put(bytes(createKey(event.getTimeStamp(), currentSequence)), bytes(createValue(event)));
    }

    private String createKey(long timestamp, long currentSequence) {
        StringJoiner key = new StringJoiner(":");
        return key.add(SEQ_KEY).add(String.valueOf(timestamp)).add(String.valueOf(currentSequence)).toString();
    }

    private String createValue(ILoggingEvent event) {
        return String.format("%d|%s|%s|%s|%s",
                event.getTimeStamp(),
                event.getLevel(),
                event.getThreadName(),
                event.getLoggerName(),
                event.getFormattedMessage());
    }

    private byte[] bytes(String value) {
        return value.getBytes(StandardCharsets.UTF_8);
    }

    private void closeDatabase() {
        if (database == null) return;
        SharedDatabase shared = sharedDatabase;
        if (shared != null && shared.database() == database) sharedDatabase = null;
        database.close();
        database = null;
    }

    @Override
    public void stop() {
        closeDatabase();
        super.stop();
    }

    private record SharedDatabase(String path, RocksDB database) {}
}
