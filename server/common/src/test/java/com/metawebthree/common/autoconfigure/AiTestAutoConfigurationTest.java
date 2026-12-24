package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.aitest.AiTestController;
import com.metawebthree.common.aitest.AiTestService;
import com.metawebthree.common.alert.AlertService;
import com.metawebthree.common.metrics.PerformanceMetricsService;
import com.metawebthree.common.trace.DistributedTraceService;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class AiTestAutoConfigurationTest {

    private final WebApplicationContextRunner runner = new WebApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(
                    CommonFeatureAutoConfiguration.class,
                    AiTestAutoConfiguration.class));

    @Test
    void aiTestingIsDisabledByDefault() {
        runner.run(context -> {
            assertThat(context).doesNotHaveBean(AiTestService.class);
            assertThat(context).doesNotHaveBean(AiTestController.class);
        });
    }

    @Test
    void aiTestingRequiresTraceMetricsAndAlertFeatures() {
        runner.withPropertyValues("meta.common.features.ai-test.enabled=true")
                .run(context -> {
                    assertThat(context).doesNotHaveBean(AiTestService.class);
                    assertThat(context).doesNotHaveBean(AiTestController.class);
                });
    }

    @Test
    void aiTestingIsRegisteredWhenAllRequiredFeaturesAreAvailable() {
        runner.withPropertyValues("meta.common.features.ai-test.enabled=true")
                .withBean(DistributedTraceService.class, () -> mock(DistributedTraceService.class))
                .withBean(PerformanceMetricsService.class, () -> mock(PerformanceMetricsService.class))
                .withBean(AlertService.class, () -> mock(AlertService.class))
                .run(context -> {
                    assertThat(context).hasSingleBean(AiTestService.class);
                    assertThat(context).hasSingleBean(AiTestController.class);
                });
    }

    @Test
    void customAiTestServiceOverridesTheDefault() {
        AiTestService custom = mock(AiTestService.class);
        runner.withPropertyValues("meta.common.features.ai-test.enabled=true")
                .withBean(DistributedTraceService.class, () -> mock(DistributedTraceService.class))
                .withBean(PerformanceMetricsService.class, () -> mock(PerformanceMetricsService.class))
                .withBean(AlertService.class, () -> mock(AlertService.class))
                .withBean(AiTestService.class, () -> custom)
                .run(context -> {
                    assertThat(context.getBean(AiTestService.class)).isSameAs(custom);
                    assertThat(context).hasSingleBean(AiTestController.class);
                });
    }
}
