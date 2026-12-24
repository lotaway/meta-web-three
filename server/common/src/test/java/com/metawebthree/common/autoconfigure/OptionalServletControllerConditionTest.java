package com.metawebthree.common.autoconfigure;

import com.meta.common.audit.AuditController;
import com.metawebthree.common.aitest.AiTestController;
import com.metawebthree.common.exception.GlobalExceptionHandler;
import com.metawebthree.common.exception.Resilience4jExceptionHandler;
import com.metawebthree.common.alert.AlertController;
import com.metawebthree.common.audit.OperationLogController;
import com.metawebthree.common.metrics.PerformanceMetricsController;
import com.metawebthree.common.trace.TraceController;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.runner.ReactiveWebApplicationContextRunner;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.Import;

import static org.assertj.core.api.Assertions.assertThat;

class OptionalServletControllerConditionTest {

    @Test
    void optionalServletControllersAreNotRegisteredInReactiveApplications() {
        new ReactiveWebApplicationContextRunner()
                .withUserConfiguration(ControllerImports.class)
                .withPropertyValues(
                        "meta.common.features.legacy-audit.enabled=true",
                        "meta.common.features.ai-test.enabled=true",
                        "meta.common.features.alert.enabled=true",
                        "meta.common.features.metrics.enabled=true",
                        "meta.common.features.audit.enabled=true",
                        "meta.common.features.trace.enabled=true")
                .run(context -> {
                    assertThat(context).doesNotHaveBean(AuditController.class);
                    assertThat(context).doesNotHaveBean(AiTestController.class);
                    assertThat(context).doesNotHaveBean(AlertController.class);
                    assertThat(context).doesNotHaveBean(PerformanceMetricsController.class);
                    assertThat(context).doesNotHaveBean(OperationLogController.class);
                    assertThat(context).doesNotHaveBean(TraceController.class);
                    assertThat(context).doesNotHaveBean(GlobalExceptionHandler.class);
                    assertThat(context).doesNotHaveBean(Resilience4jExceptionHandler.class);
                });
    }

    @Configuration(proxyBeanMethods = false)
    @Import({
            AuditController.class,
            AiTestController.class,
            AlertController.class,
            PerformanceMetricsController.class,
            OperationLogController.class,
            TraceController.class,
            GlobalExceptionHandler.class,
            Resilience4jExceptionHandler.class
    })
    static class ControllerImports {
    }
}
