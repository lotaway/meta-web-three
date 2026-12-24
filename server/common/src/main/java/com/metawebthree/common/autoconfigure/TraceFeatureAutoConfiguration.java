package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.trace.DistributedTraceService;
import com.metawebthree.common.trace.RequestIdFilter;
import com.metawebthree.common.trace.TraceAspect;
import com.metawebthree.common.trace.TraceController;

@AutoConfiguration
@ConditionalOnClass(name = {"org.apache.skywalking.apm.toolkit.trace.TraceContext", "org.apache.dubbo.config.annotation.DubboService"})
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@ConditionalOnProperty(prefix = "meta.common.features.trace", name = "enabled", havingValue = "true")
public class TraceFeatureAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean
    DistributedTraceService distributedTraceService() {
        return new DistributedTraceService();
    }

    @Bean
    @ConditionalOnMissingBean
    RequestIdFilter requestIdFilter() {
        return new RequestIdFilter();
    }

    @Bean
    @ConditionalOnMissingBean
    TraceAspect traceAspect() {
        return new TraceAspect();
    }

    @Bean
    @ConditionalOnMissingBean
    TraceController traceController() {
        return new TraceController();
    }
}
