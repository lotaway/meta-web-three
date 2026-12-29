package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.filter.TenantContextFilter;
import com.metawebthree.common.security.EncryptionAspect;
import com.metawebthree.common.security.EncryptionService;
import com.metawebthree.common.trace.DistributedTraceService;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;
import io.micrometer.core.instrument.MeterRegistry;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import com.metawebthree.common.alert.AlertService;
import com.metawebthree.common.metrics.PerformanceMetricsAspect;
import com.metawebthree.common.metrics.PerformanceMetricsService;

import static org.assertj.core.api.Assertions.assertThat;

class CommonFeatureAutoConfigurationTest {

    private final WebApplicationContextRunner runner = new WebApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(CommonFeatureAutoConfiguration.class));

    @Test
    void optionalFeaturesAreDisabledByDefault() {
        runner.run(context -> {
            assertThat(context).doesNotHaveBean(TenantContextFilter.class);
            assertThat(context).doesNotHaveBean(DistributedTraceService.class);
            assertThat(context).doesNotHaveBean(EncryptionService.class);
            assertThat(context).doesNotHaveBean(EncryptionAspect.class);
        });
    }

    @Test
    void encryptionCanBeEnabledIndependently() {
        runner.withPropertyValues(
                        "meta.common.features.encryption.enabled=true",
                        "security.encryption.password=test-encryption-password-with-at-least-32-bytes",
                        "security.encryption.salt=test-encryption-salt-2026")
                .run(context -> {
                    assertThat(context).hasSingleBean(EncryptionService.class);
                    assertThat(context).hasSingleBean(EncryptionAspect.class);
                    assertThat(context).doesNotHaveBean(TenantContextFilter.class);
                    assertThat(context).doesNotHaveBean(DistributedTraceService.class);
                });
    }

    @Test
    void metricsCanBeEnabledWithoutAlerting() {
        runner.withPropertyValues("meta.common.features.metrics.enabled=true")
                .withBean(MeterRegistry.class, SimpleMeterRegistry::new)
                .run(context -> {
                    assertThat(context).hasSingleBean(PerformanceMetricsService.class);
                    assertThat(context).hasSingleBean(PerformanceMetricsAspect.class);
                    assertThat(context).doesNotHaveBean(AlertService.class);
                });
    }

    @Test
    void customEncryptionServiceOverridesTheDefault() {
        EncryptionService custom = new EncryptionService();
        runner.withPropertyValues(
                        "meta.common.features.encryption.enabled=true",
                        "security.encryption.password=test-encryption-password-with-at-least-32-bytes",
                        "security.encryption.salt=test-encryption-salt-2026")
                .withBean(EncryptionService.class, () -> custom)
                .run(context -> {
                    assertThat(context.getBean(EncryptionService.class)).isSameAs(custom);
                    assertThat(context).hasSingleBean(EncryptionAspect.class);
                });
    }

    @Test
    void tenantContextCanBeEnabledIndependently() {
        runner.withPropertyValues("meta.common.features.tenant.enabled=true")
                .run(context -> {
                    assertThat(context).hasSingleBean(TenantContextFilter.class);
                    assertThat(context).doesNotHaveBean(EncryptionService.class);
                    assertThat(context).doesNotHaveBean(DistributedTraceService.class);
                });
    }
}
