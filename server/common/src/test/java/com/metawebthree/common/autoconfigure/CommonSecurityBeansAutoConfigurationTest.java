package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.VO.PageConfigVO;
import com.metawebthree.common.auth.TokenBlacklistService;
import com.metawebthree.common.utils.UserJwtUtil;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.autoconfigure.context.ConfigurationPropertiesAutoConfiguration;
import org.springframework.boot.test.context.runner.ReactiveWebApplicationContextRunner;
import org.springframework.boot.test.context.FilteredClassLoader;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class CommonSecurityBeansAutoConfigurationTest {

    private final ReactiveWebApplicationContextRunner runner = new ReactiveWebApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(
                    ConfigurationPropertiesAutoConfiguration.class,
                    CommonSecurityBeansAutoConfiguration.class,
                    JwtAutoConfiguration.class));

    @Test
    void optionalSecurityHelpersAreDisabledByDefault() {
        runner.run(context -> {
            assertThat(context).doesNotHaveBean(UserJwtUtil.class);
            assertThat(context).doesNotHaveBean(PageConfigVO.class);
            assertThat(context).doesNotHaveBean(TokenBlacklistService.class);
        });
    }

    @Test
    void jwtHelperCanBeEnabledAndOverridden() {
        runner.withPropertyValues(
                        "meta.common.features.jwt.enabled=true",
                        "jwt.secret=test-jwt-secret-with-at-least-sixty-four-utf8-bytes-for-hs512-2026")
                .run(context -> assertThat(context).hasSingleBean(UserJwtUtil.class));

        UserJwtUtil custom = mock(UserJwtUtil.class);
        runner.withPropertyValues("meta.common.features.jwt.enabled=true")
                .withBean(UserJwtUtil.class, () -> custom)
                .run(context -> assertThat(context.getBean(UserJwtUtil.class)).isSameAs(custom));
    }

    @Test
    void jwtHelperIsSkippedWhenOptionalJjwtClassesAreMissing() {
        runner.withClassLoader(new FilteredClassLoader("io.jsonwebtoken"))
                .withPropertyValues("meta.common.features.jwt.enabled=true")
                .run(context -> assertThat(context).doesNotHaveBean("userJwtUtil"));
    }

    @Test
    void pageConfigIsEnabledOnlyForServicesThatUseIt() {
        runner.withPropertyValues(
                        "meta.common.features.page-config.enabled=true",
                        "page-config.page-size=35")
                .run(context -> {
                    assertThat(context).hasSingleBean(PageConfigVO.class);
                    assertThat(context.getBean(PageConfigVO.class).getPageSize()).isEqualTo(35);
                });
    }
}
