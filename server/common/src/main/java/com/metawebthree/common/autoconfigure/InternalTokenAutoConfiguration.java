package com.metawebthree.common.autoconfigure;

import java.util.UUID;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.utils.InternalTokenUtil;

@AutoConfiguration
@ConditionalOnProperty(prefix = "meta.common.features.internal-token", name = "enabled", havingValue = "true")
@EnableConfigurationProperties(InternalTokenProperties.class)
public class InternalTokenAutoConfiguration {

    private static final Logger log = LoggerFactory.getLogger(InternalTokenAutoConfiguration.class);

    @Bean
    @ConditionalOnMissingBean
    public InternalTokenUtil internalTokenUtil(InternalTokenProperties properties) {
        String secret = properties.getSecret();
        if (secret == null || secret.isBlank()) {
            secret = UUID.randomUUID().toString();
            log.warn("internal-token.secret is not configured; using a random per-boot value. "
                + "Set INTERNAL_TOKEN_SECRET on every service (gateway and downstream) for token auth to work.");
        }
        return new InternalTokenUtil(secret, properties.getTimeoutSeconds());
    }
}
