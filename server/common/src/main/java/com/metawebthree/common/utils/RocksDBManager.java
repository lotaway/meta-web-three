package com.metawebthree.common.utils;

import com.fasterxml.jackson.databind.ObjectMapper;

import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;

import org.rocksdb.Options;
import org.rocksdb.RocksDB;
import org.rocksdb.RocksDBException;
import org.rocksdb.RocksIterator;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.scheduling.annotation.EnableScheduling;
import org.springframework.scheduling.annotation.Scheduled;

import java.io.File;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.StringJoiner;

@EnableScheduling
@ConditionalOnClass(name = "org.rocksdb.RocksDB")
@ConditionalOnMissingBean(RocksDBManager.class)
@ConditionalOnProperty(prefix = "meta.common.features.rocksdb-manager", name = "enabled", havingValue = "true")
public class RocksDBManager {

    @Value("${logging.data-path:logs/rocksdb-data}")
    private String BASE_PATH;

    @Value("${logging.expire-time}")
    private long EXPIRE_TIME;

    private RocksDB db;
    private final ObjectMapper mapper = new ObjectMapper();

    @PostConstruct
    public void init() throws RocksDBException {
        RocksDB.loadLibrary();
        boolean result = createDirectory(BASE_PATH);
        if (!result) {
            throw new RocksDBException("Failed to create directory: " + BASE_PATH);
        }
        String basePath = new File(BASE_PATH).getAbsolutePath();
        try (Options options = new Options().setCreateIfMissing(true)) {
            this.db = RocksDB.open(options, basePath);
        }
    }

    public void init(String path, long expireTime) throws RocksDBException {
        this.close();
        this.BASE_PATH = path;
        this.EXPIRE_TIME = expireTime;
        this.init();
    }

    private boolean createDirectory(String path) {
        File file = new File(path);
        if (!file.exists()) {
            return file.mkdirs();
        }
        return true;
    }

    public void saveLog(String topic, String type, Object log) throws Exception {
        String key = getKey(topic, type);
        db.put(key.getBytes(), mapper.writeValueAsBytes(log));
    }

    protected StringJoiner getPrefix(String topic, String type) {
        var sj = new StringJoiner(":");
        sj.add("Business").add(topic).add(type);
        return sj;
    }

    protected String getKey(String topic, String type) {
        var sj = getPrefix(topic, type);
        sj.add(String.valueOf(System.currentTimeMillis()));
        String key = sj.toString();
        return key;
    }

    public <T> List<T> getLogs(String topic, String type, Class<T> clazz) throws Exception {
        List<T> result = new ArrayList<>();
        String prefix = getPrefix(topic, type).toString() + ":";
        try (RocksIterator it = db.newIterator()) {
            for (it.seek(prefix.getBytes()); it.isValid(); it.next()) {
                String k = new String(it.key());
                if (!k.startsWith(prefix))
                    break;
                result.add(mapper.readValue(it.value(), clazz));
            }
        }
        return result;
    }

    @Scheduled(cron = "0 0 3 * * ? ")
    public void cleanExpired() throws RocksDBException {
        try (RocksIterator it = db.newIterator()) {
            long now = Instant.now().toEpochMilli();
            for (it.seekToFirst(); it.isValid(); it.next()) {
                String key = new String(it.key());
                String[] parts = key.split(":");
                if (parts.length < 4)
                    continue;
                long ts;
                try {
                    ts = Long.parseLong(parts[parts.length - 1]);
                } catch (NumberFormatException e) {
                    continue;
                }
                if (now - ts > EXPIRE_TIME) {
                    db.delete(it.key());
                }
            }
        }
    }

    public void clean(String topic, String type) throws RocksDBException {
        String prefix = getPrefix(topic, type).toString() + ":";
        try (RocksIterator it = db.newIterator()) {
            for (it.seek(prefix.getBytes()); it.isValid(); it.next()) {
                String k = new String(it.key());
                if (!k.startsWith(prefix))
                    break;
                db.delete(it.key());
            }
        }
    }

    @PreDestroy
    public void close() {
        if (db != null) {
            db.close();
            db = null;
        }
    }
}
