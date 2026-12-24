package com.metawebthree.common.autoconfigure;

import io.swagger.v3.oas.models.OpenAPI;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.boot.test.context.FilteredClassLoader;

import static org.assertj.core.api.Assertions.assertThat;

class SwaggerAutoConfigurationTest {

    private final ApplicationContextRunner runner = new ApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(SwaggerAutoConfiguration.class));

    @Test
    void registersOpenApiWhenSwaggerClassesAreAvailable() {
        runner.run(context -> assertThat(context).hasSingleBean(OpenAPI.class));
    }

    @Test
    void componentScannedSwaggerConfigIsSkippedWhenSwaggerClassesAreAbsent() {
        new ApplicationContextRunner()
                .withClassLoader(new FilteredClassLoader("io.swagger.v3.oas.models"))
                .withUserConfiguration(com.metawebthree.common.config.SwaggerConfig.class)
                .run(context -> assertThat(context).doesNotHaveBean("customOpenAPI"));
    }

    @Test
    void skipsOpenApiWhenSwaggerClassesAreAbsent() {
        runner.withClassLoader(new FilteredClassLoader("io.swagger.v3.oas.models"))
                .run(context -> assertThat(context).doesNotHaveBean(OpenAPI.class));
    }
}
