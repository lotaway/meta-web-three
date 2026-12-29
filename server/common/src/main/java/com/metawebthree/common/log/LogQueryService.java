package com.metawebthree.common.log;

import org.rocksdb.Options;
import org.rocksdb.RocksDB;
import org.rocksdb.RocksDBException;
import org.rocksdb.RocksIterator;
import com.metawebthree.common.config.LogRocksDBAppender;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;

import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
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
    private static final String SEQ_KEY = "SystemOut";
    
    @PostConstruct
    public void init() {
        db = LogRocksDBAppender.getSharedDatabase(logPath);
        if (db != null) {
            return;
        }
        RocksDB.loadLibrary();
        try (final Options options = new Options().setCreateIfMissing(true)) {
            String path = new File(logPath).getAbsolutePath();
            
            File dir = new File(path);
            if (!dir.exists() && !dir.mkdirs()) {
                throw new IllegalStateException("Failed to create RocksDB log directory: " + path);
            }
            
            db = RocksDB.open(options, path);
            ownsDatabase = true;
        } catch (RocksDBException e) {
            logger.error("Failed to open RocksDB for log querying at {}", logPath, e);
            throw new IllegalStateException("Failed to open RocksDB for log querying at " + logPath, e);
        }
    }

    public List<LogEntry> queryLogs(LogQueryRequest request) {
        List<LogEntry> results = new ArrayList<>();
        
        if (db == null) {
            throw new IllegalStateException("RocksDB log query is not initialized");
        }
        
        try (final RocksIterator iterator = db.newIterator()) {
            iterator.seekToFirst();
            
            int count = 0;
            while (iterator.isValid() && count < request.getLimit()) {
                String key = new String(iterator.key());
                String value = new String(iterator.value());
                
                LogEntry entry = parseLogEntry(key, value);
                
                if (entry != null && matchesFilter(entry, request)) {
                    results.add(entry);
                    count++;
                }
                
                iterator.next();
            }
        } catch (Exception e) {
            logger.error("Error querying logs", e);
            throw new IllegalStateException("Failed to query logs from RocksDB", e);
        }
        
        return results;
    }

    private LogEntry parseLogEntry(String key, String value) {
        try {
            String[] parts = value.split("\\|", 5);
            if (parts.length >= 5) {
                LogEntry entry = new LogEntry();
                entry.setTimestamp(Long.parseLong(parts[0]));
                entry.setLevel(parts[1]);
                entry.setThread(parts[2]);
                entry.setLoggerName(parts[3]);
                entry.setMessage(parts[4]);
                entry.setKey(key);
                return entry;
            }
        } catch (Exception e) {
        }
        return null;
    }

    private boolean matchesFilter(LogEntry entry, LogQueryRequest request) {
        if (request.getStartTime() != null && entry.getTimestamp() < request.getStartTime()) {
            return false;
        }
        if (request.getEndTime() != null && entry.getTimestamp() > request.getEndTime()) {
            return false;
        }
        
        if (request.getLevel() != null && !request.getLevel().isEmpty()) {
            if (!entry.getLevel().equalsIgnoreCase(request.getLevel())) {
                return false;
            }
        }
        
        if (request.getKeyword() != null && !request.getKeyword().isEmpty()) {
            if (!entry.getMessage().contains(request.getKeyword()) &&
                !entry.getLoggerName().contains(request.getKeyword())) {
                return false;
            }
        }
        
        if (request.getLoggerName() != null && !request.getLoggerName().isEmpty()) {
            if (!entry.getLoggerName().contains(request.getLoggerName())) {
                return false;
            }
        }
        
        return true;
    }

    public LogStatistics getLogStatistics(Long startTime, Long endTime) {
        LogStatistics stats = new LogStatistics();
        
        if (db == null) {
            throw new IllegalStateException("RocksDB log query is not initialized");
        }
        
        try (final RocksIterator iterator = db.newIterator()) {
            iterator.seekToFirst();
            
            while (iterator.isValid()) {
                String value = new String(iterator.value());
                LogEntry entry = parseLogEntry(new String(iterator.key()), value);
                
                if (entry != null) {
                    if (startTime != null && entry.getTimestamp() < startTime) {
                        iterator.next();
                        continue;
                    }
                    if (endTime != null && entry.getTimestamp() > endTime) {
                        iterator.next();
                        continue;
                    }
                    
                    stats.incrementTotal();
                    stats.incrementLevel(entry.getLevel());
                }
                
                iterator.next();
            }
        } catch (Exception e) {
            logger.error("Error getting log statistics", e);
            throw new IllegalStateException("Failed to get log statistics from RocksDB", e);
        }
        
        return stats;
    }
    
    @PreDestroy
    public void cleanup() {
        if (ownsDatabase && db != null) {
            db.close();
        }
    }
}
