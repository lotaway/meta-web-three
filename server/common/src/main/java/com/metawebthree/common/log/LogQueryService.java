package com.metawebthree.common.log;

import com.metawebthree.common.config.LogRocksDBAppender;
import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import org.rocksdb.Options;
import org.rocksdb.RocksDB;
import org.rocksdb.RocksDBException;
import org.rocksdb.RocksIterator;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.util.ArrayList;
import java.util.List;

@ConditionalOnProperty(prefix = "meta.common.features.log-query", name = "enabled", havingValue = "true")
@ConditionalOnProperty(prefix = "meta.common.features.log-storage", name = "enabled", havingValue = "true")
public class LogQueryService {

    private static final Logger logger = LoggerFactory.getLogger(LogQueryService.class);

    @Value("${logging.rocksdb-log-path:logs/rocksdb-logs}")
    private String logPath;

    private RocksDB db;
    private boolean ownsDatabase;

    @PostConstruct
    public void init() {
        db = LogRocksDBAppender.getSharedDatabase(logPath);
        if (db != null) return;
        db = openDatabase(logPath);
        ownsDatabase = true;
    }

    private RocksDB openDatabase(String path) {
        RocksDB.loadLibrary();
        String absolutePath = new File(path).getAbsolutePath();
        createDirectory(absolutePath);
        try (Options options = new Options().setCreateIfMissing(true)) {
            return RocksDB.open(options, absolutePath);
        } catch (RocksDBException e) {
            logger.error("Failed to open RocksDB for log querying at {}", absolutePath, e);
            throw new IllegalStateException("Failed to open RocksDB for log querying at " + absolutePath, e);
        }
    }

    private void createDirectory(String path) {
        File directory = new File(path);
        if (!directory.exists() && !directory.mkdirs()) {
            throw new IllegalStateException("Failed to create RocksDB log directory: " + path);
        }
        if (!directory.isDirectory()) {
            throw new IllegalStateException("RocksDB log path is not a directory: " + path);
        }
    }

    public List<LogEntry> queryLogs(LogQueryRequest request) {
        requireDatabase();
        try (RocksIterator iterator = db.newIterator()) {
            return collectLogs(iterator, request);
        } catch (Exception e) {
            logger.error("Failed to query logs from RocksDB", e);
            throw new IllegalStateException("Failed to query logs from RocksDB", e);
        }
    }

    private List<LogEntry> collectLogs(RocksIterator iterator, LogQueryRequest request) {
        List<LogEntry> results = new ArrayList<>();
        iterator.seekToFirst();
        while (iterator.isValid() && results.size() < request.getLimit()) {
            LogEntry entry = parseLogEntry(new String(iterator.key()), new String(iterator.value()));
            if (matchesFilter(entry, request)) results.add(entry);
            iterator.next();
        }
        return results;
    }

    private LogEntry parseLogEntry(String key, String value) {
        String[] parts = value.split("\\|", 5);
        if (parts.length < 5) throw new IllegalArgumentException("Malformed log entry: " + key);
        LogEntry entry = new LogEntry();
        entry.setTimestamp(parseTimestamp(parts[0], key));
        entry.setLevel(parts[1]);
        entry.setThread(parts[2]);
        entry.setLoggerName(parts[3]);
        entry.setMessage(parts[4]);
        entry.setKey(key);
        return entry;
    }

    private long parseTimestamp(String value, String key) {
        try {
            return Long.parseLong(value);
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException("Invalid timestamp in log entry: " + key, e);
        }
    }

    private boolean matchesFilter(LogEntry entry, LogQueryRequest request) {
        return matchesTimeRange(entry, request)
                && matchesLevel(entry, request)
                && matchesKeyword(entry, request)
                && matchesLoggerName(entry, request);
    }

    private boolean matchesTimeRange(LogEntry entry, LogQueryRequest request) {
        Long startTime = request.getStartTime();
        Long endTime = request.getEndTime();
        return (startTime == null || entry.getTimestamp() >= startTime)
                && (endTime == null || entry.getTimestamp() <= endTime);
    }

    private boolean matchesLevel(LogEntry entry, LogQueryRequest request) {
        String level = request.getLevel();
        return level == null || level.isEmpty() || entry.getLevel().equalsIgnoreCase(level);
    }

    private boolean matchesKeyword(LogEntry entry, LogQueryRequest request) {
        String keyword = request.getKeyword();
        return keyword == null || keyword.isEmpty()
                || entry.getMessage().contains(keyword)
                || entry.getLoggerName().contains(keyword);
    }

    private boolean matchesLoggerName(LogEntry entry, LogQueryRequest request) {
        String loggerName = request.getLoggerName();
        return loggerName == null || loggerName.isEmpty() || entry.getLoggerName().contains(loggerName);
    }

    public LogStatistics getLogStatistics(Long startTime, Long endTime) {
        requireDatabase();
        try (RocksIterator iterator = db.newIterator()) {
            return collectStatistics(iterator, startTime, endTime);
        } catch (Exception e) {
            logger.error("Failed to get log statistics from RocksDB", e);
            throw new IllegalStateException("Failed to get log statistics from RocksDB", e);
        }
    }

    private LogStatistics collectStatistics(RocksIterator iterator, Long startTime, Long endTime) {
        LogStatistics statistics = new LogStatistics();
        iterator.seekToFirst();
        while (iterator.isValid()) {
            LogEntry entry = parseLogEntry(new String(iterator.key()), new String(iterator.value()));
            if (matchesTimeRange(entry, startTime, endTime)) {
                statistics.incrementTotal();
                statistics.incrementLevel(entry.getLevel());
            }
            iterator.next();
        }
        return statistics;
    }

    private boolean matchesTimeRange(LogEntry entry, Long startTime, Long endTime) {
        return (startTime == null || entry.getTimestamp() >= startTime)
                && (endTime == null || entry.getTimestamp() <= endTime);
    }

    private void requireDatabase() {
        if (db == null) throw new IllegalStateException("RocksDB log query is not initialized");
    }

    @PreDestroy
    public void cleanup() {
        if (ownsDatabase && db != null) db.close();
    }
}
