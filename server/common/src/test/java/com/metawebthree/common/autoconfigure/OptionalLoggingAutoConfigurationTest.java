package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.annotations.LogMethodAspect;
import com.metawebthree.common.aop.LoggerAop;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class OptionalLoggingAutoConfigurationTest {

    private final ApplicationContextRunner methodLoggingRunner = new ApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(MethodLoggingAutoConfiguration.class));

    private final ApplicationContextRunner controllerLoggingRunner = new ApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(ControllerLoggingAutoConfiguration.class));

    @Test
    void methodLoggingIsDisabledByDefault() {
        methodLoggingRunner.run(context -> assertThat(context).doesNotHaveBean(LogMethodAspect.class));
    }

    @Test
    void methodLoggingCanBeEnabled() {
        methodLoggingRunner.withPropertyValues("meta.common.features.method-logging.enabled=true")
                .run(context -> assertThat(context).hasSingleBean(LogMethodAspect.class));
    }

    @Test
    void methodLoggingCanBeOverridden() {
        LogMethodAspect custom = mock(LogMethodAspect.class);
        methodLoggingRunner.withPropertyValues("meta.common.features.method-logging.enabled=true")
                .withBean(LogMethodAspect.class, () -> custom)
                .run(context -> assertThat(context.getBean(LogMethodAspect.class)).isSameAs(custom));
    }

    @Test
    void controllerLoggingIsDisabledByDefault() {
        controllerLoggingRunner.run(context -> assertThat(context).doesNotHaveBean(LoggerAop.class));
    }

    @Test
    void controllerLoggingCanBeEnabled() {
        controllerLoggingRunner.withPropertyValues("meta.common.features.controller-logging.enabled=true")
                .run(context -> assertThat(context).hasSingleBean(LoggerAop.class));
    }
}
