package com.metawebthree.common.autoconfigure;

import com.baomidou.mybatisplus.core.handlers.MetaObjectHandler;
import com.baomidou.mybatisplus.extension.plugins.MybatisPlusInterceptor;
import com.baomidou.mybatisplus.autoconfigure.ConfigurationCustomizer;
import com.metawebthree.common.config.MybatisPlusDefaultConfig;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.boot.test.context.FilteredClassLoader;
import org.springframework.context.annotation.Configuration;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class MybatisPlusDefaultsAutoConfigurationTest {

    private final ApplicationContextRunner runner = new ApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(
                    DatabaseAutoConfiguration.class,
                    MybatisPlusDefaultsAutoConfiguration.class,
                    MybatisPlusPaginationAutoConfiguration.class));

    @Test
    void databaseDefaultsAreDisabledWhenDatabaseIsNotEnabled() {
        runner.run(context -> {
            assertThat(context).doesNotHaveBean(MybatisPlusInterceptor.class);
            assertThat(context).doesNotHaveBean(ConfigurationCustomizer.class);
            assertThat(context).doesNotHaveBean(MetaObjectHandler.class);
        });
    }

    @Test
    void databaseDefaultsAreRegisteredWhenEnabled() {
        runner.withPropertyValues("meta.common.storage.database.enabled=true")
                .run(context -> {
                    assertThat(context).hasSingleBean(MybatisPlusInterceptor.class);
                    assertThat(context).hasSingleBean(ConfigurationCustomizer.class);
                    assertThat(context).hasSingleBean(MetaObjectHandler.class);
                });
    }

    @Test
    void nonPaginationDefaultsRemainAvailableWithoutOptionalJsqlparser() {
        runner.withClassLoader(new FilteredClassLoader(
                        "com.baomidou.mybatisplus.extension.plugins.inner.PaginationInnerInterceptor"))
                .withPropertyValues("meta.common.storage.database.enabled=true")
                .run(context -> {
                    assertThat(context).doesNotHaveBean(MybatisPlusInterceptor.class);
                    assertThat(context).hasSingleBean(ConfigurationCustomizer.class);
                    assertThat(context).hasSingleBean(MetaObjectHandler.class);
                });
    }

    @Test
    void serviceProvidedMybatisConfigurationPreventsDuplicateDefaults() {
        runner.withPropertyValues("meta.common.storage.database.enabled=true")
                .withUserConfiguration(ServiceMybatisConfig.class)
                .run(context -> {
                    assertThat(context).hasSingleBean(MybatisPlusInterceptor.class);
                    assertThat(context).hasSingleBean(ConfigurationCustomizer.class);
                    assertThat(context).hasSingleBean(MetaObjectHandler.class);
                });
    }

    @Test
    void customMybatisBeansOverrideOnlyTheirMatchingDefaults() {
        MybatisPlusInterceptor customInterceptor = mock(MybatisPlusInterceptor.class);
        MetaObjectHandler customHandler = mock(MetaObjectHandler.class);

        runner.withPropertyValues("meta.common.storage.database.enabled=true")
                .withBean(MybatisPlusInterceptor.class, () -> customInterceptor)
                .withBean(MetaObjectHandler.class, () -> customHandler)
                .run(context -> {
                    assertThat(context.getBean(MybatisPlusInterceptor.class)).isSameAs(customInterceptor);
                    assertThat(context.getBean(MetaObjectHandler.class)).isSameAs(customHandler);
                    assertThat(context).hasSingleBean(ConfigurationCustomizer.class);
                });
    }

    @Configuration(proxyBeanMethods = false)
    static class ServiceMybatisConfig extends MybatisPlusDefaultConfig {
    }
}
