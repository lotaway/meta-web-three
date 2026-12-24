package com.metawebthree.common.governance;

import io.github.resilience4j.circuitbreaker.CircuitBreakerRegistry;
import io.github.resilience4j.ratelimiter.RateLimiterRegistry;
import io.github.resilience4j.retry.RetryRegistry;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;
import org.springframework.context.annotation.ComponentScan;
import org.springframework.context.annotation.Configuration;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class ServiceGovernanceAutoConfigurationTest {

    private final WebApplicationContextRunner webRunner = new WebApplicationContextRunner()
            .withUserConfiguration(GovernanceComponentScan.class);

    private final ApplicationContextRunner runner = new ApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(ServiceGovernanceAutoConfiguration.class))
            .withBean(RateLimiterRegistry.class, () -> mock(RateLimiterRegistry.class));

    @Test
    void componentScanningDoesNotRegisterGovernanceControllerByDefault() {
        webRunner.run(context -> assertThat(context).doesNotHaveBean(ServiceGovernanceController.class));
    }

    @Test
    void governanceIsDisabledByDefault() {
        runner.run(context -> {
            assertThat(context).doesNotHaveBean(ServiceGovernanceProperties.class);
            assertThat(context).doesNotHaveBean(CircuitBreakerRegistry.class);
            assertThat(context).doesNotHaveBean(RetryRegistry.class);
            assertThat(context).doesNotHaveBean(ServiceGovernanceHealthIndicator.class);
        });
    }

    @Test
    void customGovernanceAspectOverridesTheDefault() {
        ServiceGovernanceAspect custom = mock(ServiceGovernanceAspect.class);
        runner.withPropertyValues("meta.common.features.service-governance.enabled=true")
                .withBean(ServiceGovernanceAspect.class, () -> custom)
                .run(context -> assertThat(context.getBean(ServiceGovernanceAspect.class)).isSameAs(custom));
    }

    @Test
    void governanceCanBeEnabledExplicitly() {
        runner.withPropertyValues("meta.common.features.service-governance.enabled=true")
                .run(context -> {
                    assertThat(context).hasSingleBean(ServiceGovernanceProperties.class);
                    assertThat(context).hasSingleBean(CircuitBreakerRegistry.class);
                    assertThat(context).hasSingleBean(RetryRegistry.class);
                    assertThat(context).hasSingleBean(ServiceGovernanceHealthIndicator.class);
                });
    }
    @Configuration(proxyBeanMethods = false)
    @ComponentScan(basePackageClasses = ServiceGovernanceController.class)
    static class GovernanceComponentScan {
    }
}
