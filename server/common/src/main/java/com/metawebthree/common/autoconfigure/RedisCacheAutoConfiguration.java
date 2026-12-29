package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.auth.TokenBlacklistChecker;
import com.metawebthree.common.auth.TokenBlacklistService;
import com.metawebthree.common.config.RedisCacheConfig;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.Import;
import org.springframework.data.redis.core.RedisTemplate;
import org.springframework.data.redis.core.StringRedisTemplate;

@AutoConfiguration(before = org.springframework.boot.autoconfigure.data.redis.RedisAutoConfiguration.class)
@ConditionalOnClass(RedisTemplate.class)
@ConditionalOnProperty(prefix = "meta.common.storage.redis", name = "enabled", havingValue = "true")
@EnableConfigurationProperties(CommonStorageProperties.class)
@Import({RedisCacheConfig.class, RedisCacheAutoConfiguration.DistributedCacheConfiguration.class})
public class RedisCacheAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean(TokenBlacklistChecker.class)
    TokenBlacklistChecker tokenBlacklistService(StringRedisTemplate redisTemplate) {
        return new TokenBlacklistService(redisTemplate);
    }

    @Configuration(proxyBeanMethods = false)
    @ConditionalOnClass(name = {
            "org.springframework.cache.caffeine.CaffeineCacheManager",
            "com.github.benmanes.caffeine.cache.Caffeine"
    })
    static class DistributedCacheConfiguration {

        @Bean
        @ConditionalOnMissingBean
        com.metawebthree.common.services.DistributedCacheService distributedCacheService(
                RedisTemplate<String, Object> redisTemplate,
                org.springframework.beans.factory.ObjectProvider<org.springframework.cache.caffeine.CaffeineCacheManager> provider) {
            return new com.metawebthree.common.services.DistributedCacheService(redisTemplate, provider);
        }
    }
}
