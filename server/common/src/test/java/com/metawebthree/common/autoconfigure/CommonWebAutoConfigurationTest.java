package com.metawebthree.common.autoconfigure;

import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;
import org.springframework.boot.test.context.runner.ReactiveWebApplicationContextRunner;
import com.metawebthree.common.exception.GlobalExceptionHandler;
import com.metawebthree.common.config.RestClientConfig;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.security.web.SecurityFilterChain;
import org.springframework.web.servlet.config.annotation.WebMvcConfigurer;
import org.springframework.web.servlet.handler.HandlerMappingIntrospector;
import org.springframework.web.client.RestTemplate;

import static org.assertj.core.api.Assertions.assertThat;

class CommonWebAutoConfigurationTest {

    private final ReactiveWebApplicationContextRunner reactiveRunner = new ReactiveWebApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(CommonWebAutoConfiguration.class));

    private final WebApplicationContextRunner runner = new WebApplicationContextRunner()
            .withBean("mvcHandlerMappingIntrospector", HandlerMappingIntrospector.class, HandlerMappingIntrospector::new)
            .withConfiguration(AutoConfigurations.of(CommonWebAutoConfiguration.class));

    @Test
    void defaultRestTemplateIsNotRegisteredInReactiveApplications() {
        new ReactiveWebApplicationContextRunner()
                .withUserConfiguration(RestClientConfig.class)
                .run(context -> assertThat(context).doesNotHaveBean(RestTemplate.class));
    }

    @Test
    void servletDefaultsAreNotRegisteredInReactiveApplications() {
        reactiveRunner.run(context -> {
            assertThat(context).doesNotHaveBean(PasswordEncoder.class);
            assertThat(context).doesNotHaveBean(GlobalExceptionHandler.class);
            assertThat(context).doesNotHaveBean(SecurityFilterChain.class);
        });
    }

    @Test
    void servletDefaultsProvideReplaceablePasswordEncoderWithoutLegacyInterceptor() {
        runner.run(context -> {
            assertThat(context).hasSingleBean(PasswordEncoder.class);
            assertThat(context).doesNotHaveBean("webConfig");
            assertThat(context.getBeansOfType(WebMvcConfigurer.class).values())
                    .noneMatch(bean -> !bean.getClass().getName().startsWith("org.springframework.security."));
        });
    }

    @Test
    void customGlobalExceptionHandlerReplacesTheCommonDefault() {
        GlobalExceptionHandler custom = org.mockito.Mockito.mock(GlobalExceptionHandler.class);
        runner.withBean(GlobalExceptionHandler.class, () -> custom)
                .run(context -> {
                    assertThat(context.getBeansOfType(GlobalExceptionHandler.class)).hasSize(1);
                    assertThat(context.getBean(GlobalExceptionHandler.class)).isSameAs(custom);
                });
    }

    @Test
    void customSecurityFilterChainReplacesTheCommonDefault() {
        SecurityFilterChain custom = org.mockito.Mockito.mock(SecurityFilterChain.class);
        runner.withBean(SecurityFilterChain.class, () -> custom)
                .run(context -> {
                    assertThat(context.getBeansOfType(SecurityFilterChain.class)).hasSize(1);
                    assertThat(context.getBean(SecurityFilterChain.class)).isSameAs(custom);
                });
    }

    @Test
    void customPasswordEncoderOverridesTheDefault() {
        PasswordEncoder custom = org.mockito.Mockito.mock(PasswordEncoder.class);
        runner.withBean(PasswordEncoder.class, () -> custom)
                .run(context -> assertThat(context.getBean(PasswordEncoder.class)).isSameAs(custom));
    }
}
