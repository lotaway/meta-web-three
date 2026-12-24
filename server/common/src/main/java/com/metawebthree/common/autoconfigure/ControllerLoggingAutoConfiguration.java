package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.aop.LoggerAop;

@AutoConfiguration
@ConditionalOnClass(LoggerAop.class)
@ConditionalOnProperty(prefix = "meta.common.features.controller-logging", name = "enabled", havingValue = "true")
public class ControllerLoggingAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean
    LoggerAop loggerAop() {
        return new LoggerAop();
    }
}
