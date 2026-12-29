package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Import;
import org.springframework.data.redis.core.RedisTemplate;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.cache.caffeine.CaffeineCacheManager;
import org.springframework.beans.factory.ObjectProvider;

import com.metawebthree.common.auth.TokenBlacklistChecker;
import com.metawebthree.common.auth.TokenBlacklistService;
import com.metawebthree.common.config.RedisCacheConfig;
import com.metawebthree.common.services.DistributedCacheService;

@AutoConfiguration(before = org.springframework.boot.autoconfigure.data.redis.RedisAutoConfiguration.class)
@ConditionalOnClass(RedisTemplate.class)
@ConditionalOnProperty(prefix = "meta.common.storage.redis", name = "enabled", havingValue = "true")
@EnableConfigurationProperties(CommonStorageProperties.class)
@Import(RedisCacheConfig.class)
public class RedisCacheAutoConfiguration {

    @Bean
    @ConditionalOnClass(name = {
            "org.springframework.cache.caffeine.CaffeineCacheManager",
            "com.github.benmanes.caffeine.cache.Caffeine"
    })
    @ConditionalOnMissingBean
    DistributedCacheService distributedCacheService(
            RedisTemplate<String, Object> redisTemplate,
            ObjectProvider<CaffeineCacheManager> caffeineCacheManagerProvider) {
        return new DistributedCacheService(redisTemplate, caffeineCacheManagerProvider);
    }

    @Bean
    @ConditionalOnMissingBean(TokenBlacklistChecker.class)
    TokenBlacklistChecker tokenBlacklistService(StringRedisTemplate redisTemplate) {
        return new TokenBlacklistService(redisTemplate);
    }
}
