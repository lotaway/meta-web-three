package com.metawebthree.common.services;

import com.github.benmanes.caffeine.cache.Caffeine;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.cache.Cache;
import org.springframework.cache.caffeine.CaffeineCacheManager;
import org.springframework.data.redis.core.RedisTemplate;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;

import java.util.concurrent.TimeUnit;

@ConditionalOnMissingBean(DistributedCacheService.class)
@ConditionalOnProperty(prefix = "meta.common.storage.redis", name = "enabled", havingValue = "true")
public class DistributedCacheService {

    private static final String CACHE_PREFIX = "metaweb:cache:";

    private final RedisTemplate<String, Object> redisTemplate;
    private final CaffeineCacheManager caffeineCacheManager;

    public DistributedCacheService(
            RedisTemplate<String, Object> redisTemplate,
            ObjectProvider<CaffeineCacheManager> caffeineCacheManagerProvider) {
        this.redisTemplate = redisTemplate;
        this.caffeineCacheManager = caffeineCacheManagerProvider.getIfAvailable(() -> {
            CaffeineCacheManager manager = new CaffeineCacheManager();
            manager.setCaffeine(Caffeine.newBuilder()
                    .maximumSize(1000)
                    .expireAfterWrite(5, TimeUnit.MINUTES)
                    .recordStats());
            return manager;
        });
    }

    @SuppressWarnings("unchecked")
    public <T> T get(String cacheName, String key) {
        Cache localCache = caffeineCacheManager.getCache(cacheName);
        if (localCache != null) {
            Cache.ValueWrapper cached = localCache.get(key);
            if (cached != null) return (T) cached.get();
        }
        try {
            String redisKey = redisKey(cacheName, key);
            Object value = redisTemplate.opsForValue().get(redisKey);
            cacheReadValue(localCache, key, redisKey, value);
            return (T) value;
        } catch (Exception exception) {
            throw cacheFailure("read", cacheName, exception);
        }
    }

    public void put(String cacheName, String key, Object value) {
        try {
            redisTemplate.opsForValue().set(redisKey(cacheName, key), value);
            Cache localCache = caffeineCacheManager.getCache(cacheName);
            if (localCache != null) localCache.put(key, value);
        } catch (Exception exception) {
            throw cacheFailure("write", cacheName, exception);
        }
    }

    public void put(String cacheName, String key, Object value, long ttl, TimeUnit timeUnit) {
        try {
            redisTemplate.opsForValue().set(redisKey(cacheName, key), value, ttl, timeUnit);
            evictLocalValue(cacheName, key);
        } catch (Exception exception) {
            throw cacheFailure("write with TTL", cacheName, exception);
        }
    }

    public void evict(String cacheName, String key) {
        try {
            redisTemplate.delete(redisKey(cacheName, key));
            Cache localCache = caffeineCacheManager.getCache(cacheName);
            if (localCache != null) localCache.evict(key);
        } catch (Exception exception) {
            throw cacheFailure("evict", cacheName, exception);
        }
    }

    public void clear(String cacheName) {
        try {
            var keys = redisTemplate.keys(CACHE_PREFIX + cacheName + ":*");
            if (keys != null && !keys.isEmpty()) redisTemplate.delete(keys);
            Cache localCache = caffeineCacheManager.getCache(cacheName);
            if (localCache != null) localCache.clear();
        } catch (Exception exception) {
            throw cacheFailure("clear", cacheName, exception);
        }
    }

    public boolean containsKey(String cacheName, String key) {
        Cache localCache = caffeineCacheManager.getCache(cacheName);
        if (localCache != null && localCache.get(key) != null) return true;
        try {
            return Boolean.TRUE.equals(redisTemplate.hasKey(redisKey(cacheName, key)));
        } catch (Exception exception) {
            throw cacheFailure("check key", cacheName, exception);
        }
    }

    private void cacheReadValue(Cache localCache, String key, String redisKey, Object value) {
        if (localCache == null || value == null) return;
        Long ttl = redisTemplate.getExpire(redisKey, TimeUnit.MILLISECONDS);
        if (ttl == null || ttl == -2 || ttl >= 0 && ttl <= TimeUnit.MINUTES.toMillis(5)) return;
        localCache.put(key, value);
    }

    private void evictLocalValue(String cacheName, String key) {
        Cache localCache = caffeineCacheManager.getCache(cacheName);
        if (localCache != null) localCache.evict(key);
    }

    private String redisKey(String cacheName, String key) {
        return CACHE_PREFIX + cacheName + ":" + key;
    }

    private IllegalStateException cacheFailure(String operation, String cacheName, Exception cause) {
        return new IllegalStateException(
                "Redis cache " + operation + " failed for cache '" + cacheName + "'", cause);
    }
}
