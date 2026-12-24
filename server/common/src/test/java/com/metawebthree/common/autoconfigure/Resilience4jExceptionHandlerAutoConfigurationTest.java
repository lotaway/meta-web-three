package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.exception.Resilience4jExceptionHandler;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;

import static org.mockito.Mockito.mock;

import static org.assertj.core.api.Assertions.assertThat;

class Resilience4jExceptionHandlerAutoConfigurationTest {

    @Test
    void customResilience4jExceptionHandlerOverridesTheDefault() {
        Resilience4jExceptionHandler custom = mock(Resilience4jExceptionHandler.class);
        new WebApplicationContextRunner()
                .withConfiguration(AutoConfigurations.of(Resilience4jExceptionHandlerAutoConfiguration.class))
                .withBean(Resilience4jExceptionHandler.class, () -> custom)
                .run(context -> assertThat(context.getBean(Resilience4jExceptionHandler.class)).isSameAs(custom));
    }

    @Test
    void servletServicesWithResilience4jReceiveItsExceptionHandler() {
        new WebApplicationContextRunner()
                .withConfiguration(AutoConfigurations.of(Resilience4jExceptionHandlerAutoConfiguration.class))
                .run(context -> assertThat(context).hasSingleBean(Resilience4jExceptionHandler.class));
    }
}
