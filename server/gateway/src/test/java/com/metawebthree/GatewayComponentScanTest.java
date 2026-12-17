package com.metawebthree;

import org.junit.jupiter.api.Test;
import org.springframework.context.annotation.ComponentScan;
import org.springframework.core.annotation.AnnotatedElementUtils;

import static org.assertj.core.api.Assertions.assertThat;

class GatewayComponentScanTest {

    @Test
    void gatewayDoesNotScanCommonPackage() {
        ComponentScan scan = AnnotatedElementUtils.findMergedAnnotation(GatewayApplication.class, ComponentScan.class);
        assertThat(scan).as("@SpringBootApplication must expose an explicit ComponentScan").isNotNull();

        assertThat(scan.basePackages()).containsExactlyInAnyOrder(
            "com.metawebthree.config",
            "com.metawebthree.Filters",
            "com.metawebthree.gateway");

        assertThat(scan.basePackages())
            .noneMatch(pkg -> pkg.equals("com.metawebthree") || pkg.startsWith("com.metawebthree.common"));
    }

    @Test
    void commonControllersAreOutsideGatewayScanPackages() {
        String[] controllers = {
            "com.metawebthree.common.aitest.AiTestController",
            "com.metawebthree.common.audit.OperationLogController",
            "com.metawebthree.common.alert.AlertController",
            "com.metawebthree.common.log.LogQueryController",
            "com.metawebthree.common.metrics.PerformanceMetricsController",
            "com.metawebthree.common.trace.TraceController"
        };

        ComponentScan scan = AnnotatedElementUtils.findMergedAnnotation(GatewayApplication.class, ComponentScan.class);
        for (String controller : controllers) {
            assertThat(scan.basePackages()).noneMatch(controller::startsWith);
        }
    }
}
