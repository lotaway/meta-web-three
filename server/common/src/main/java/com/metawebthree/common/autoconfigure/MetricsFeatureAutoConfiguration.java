package com.metawebthree.common.autoconfigure;

import io.micrometer.core.instrument.MeterRegistry;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.metrics.PerformanceMetricsAspect;
import com.metawebthree.common.metrics.PerformanceMetricsController;
import com.metawebthree.common.metrics.PerformanceMetricsService;

@AutoConfiguration
@ConditionalOnClass(name = "org.apache.dubbo.config.annotation.DubboService")
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@ConditionalOnClass(MeterRegistry.class)
@ConditionalOnBean(MeterRegistry.class)
@ConditionalOnProperty(prefix = "meta.common.features.metrics", name = "enabled", havingValue = "true")
public class MetricsFeatureAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean
    PerformanceMetricsService performanceMetricsService() {
        return new PerformanceMetricsService();
    }

    @Bean
    @ConditionalOnMissingBean
    PerformanceMetricsAspect performanceMetricsAspect() {
        return new PerformanceMetricsAspect();
    }

    @Bean
    @ConditionalOnMissingBean
    PerformanceMetricsController performanceMetricsController() {
        return new PerformanceMetricsController();
    }
}
