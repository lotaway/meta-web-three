package com.metawebthree.common.autoconfigure;

import io.micrometer.core.instrument.MeterRegistry;
import org.springframework.boot.actuate.health.HealthEndpoint;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Import;

import com.metawebthree.common.alert.AlertAspect;
import com.metawebthree.common.alert.AlertController;
import com.metawebthree.common.alert.AlertService;
import com.metawebthree.common.audit.OperationLogAspect;
import com.metawebthree.common.audit.OperationLogController;
import com.metawebthree.common.audit.OperationLogRepository;
import com.metawebthree.common.audit.OperationLogService;
import com.metawebthree.common.filter.TenantContextFilter;
import com.metawebthree.common.metrics.PerformanceMetricsAspect;
import com.metawebthree.common.metrics.PerformanceMetricsController;
import com.metawebthree.common.metrics.PerformanceMetricsService;
import com.metawebthree.common.security.EncryptionAspect;
import com.metawebthree.common.security.EncryptionService;
import com.metawebthree.common.trace.DistributedTraceService;
import com.metawebthree.common.trace.RequestIdFilter;
import com.metawebthree.common.trace.TraceAspect;
import com.metawebthree.common.trace.TraceController;

@AutoConfiguration
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@Import({
        TenantContextFilter.class,
        RequestIdFilter.class,
        DistributedTraceService.class,
        TraceAspect.class,
        TraceController.class,
        EncryptionService.class,
        EncryptionAspect.class,
        AuditConfiguration.class,
        MonitoringConfiguration.class
})
public class CommonFeatureAutoConfiguration {

    @AutoConfiguration
    @ConditionalOnBean(OperationLogRepository.class)
    @Import({
            OperationLogService.class,
            OperationLogAspect.class,
            OperationLogController.class
    })
    static class AuditConfiguration {
    }

    @AutoConfiguration
    @ConditionalOnClass({MeterRegistry.class, HealthEndpoint.class})
    @ConditionalOnBean({MeterRegistry.class, HealthEndpoint.class})
    @Import({
            PerformanceMetricsService.class,
            PerformanceMetricsAspect.class,
            PerformanceMetricsController.class,
            AlertService.class,
            AlertAspect.class,
            AlertController.class
    })
    static class MonitoringConfiguration {
    }
}
