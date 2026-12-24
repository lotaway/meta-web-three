package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.aitest.AiTestController;
import com.metawebthree.common.aitest.AiTestService;
import com.metawebthree.common.alert.AlertService;
import com.metawebthree.common.metrics.PerformanceMetricsService;
import com.metawebthree.common.trace.DistributedTraceService;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Import;

@AutoConfiguration(after = CommonFeatureAutoConfiguration.class)
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@ConditionalOnProperty(prefix = "meta.common.features.ai-test", name = "enabled", havingValue = "true")
@ConditionalOnBean({DistributedTraceService.class, PerformanceMetricsService.class, AlertService.class})
@Import({AiTestService.class, AiTestController.class})
public class AiTestAutoConfiguration {
}
