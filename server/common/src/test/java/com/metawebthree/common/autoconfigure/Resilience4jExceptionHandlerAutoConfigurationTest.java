package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.exception.Resilience4jExceptionHandler;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;

import static org.assertj.core.api.Assertions.assertThat;

class Resilience4jExceptionHandlerAutoConfigurationTest {

    @Test
    void servletServicesWithResilience4jReceiveItsExceptionHandler() {
        new WebApplicationContextRunner()
                .withConfiguration(AutoConfigurations.of(Resilience4jExceptionHandlerAutoConfiguration.class))
                .run(context -> assertThat(context).hasSingleBean(Resilience4jExceptionHandler.class));
    }
}
