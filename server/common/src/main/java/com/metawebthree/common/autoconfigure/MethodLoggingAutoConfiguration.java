package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.annotations.LogMethodAspect;

@AutoConfiguration
@ConditionalOnClass(LogMethodAspect.class)
@ConditionalOnProperty(prefix = "meta.common.features.method-logging", name = "enabled", havingValue = "true")
public class MethodLoggingAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean
    LogMethodAspect logMethodAspect() {
        return new LogMethodAspect();
    }
}
