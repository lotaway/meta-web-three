package com.metawebthree.common.autoconfigure;

import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.web.servlet.config.annotation.WebMvcConfigurer;

import static org.assertj.core.api.Assertions.assertThat;

class CommonWebAutoConfigurationTest {

    private final WebApplicationContextRunner runner = new WebApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(CommonWebAutoConfiguration.class));

    @Test
    void servletDefaultsProvideReplaceablePasswordEncoderWithoutLegacyInterceptor() {
        runner.run(context -> {
            assertThat(context).hasSingleBean(PasswordEncoder.class);
            assertThat(context).doesNotHaveBean(WebMvcConfigurer.class);
        });
    }

    @Test
    void customPasswordEncoderOverridesTheDefault() {
        PasswordEncoder custom = org.mockito.Mockito.mock(PasswordEncoder.class);
        runner.withBean(PasswordEncoder.class, () -> custom)
                .run(context -> assertThat(context.getBean(PasswordEncoder.class)).isSameAs(custom));
    }
}
