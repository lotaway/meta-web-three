package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.annotations.PermissionChecker;
import com.metawebthree.common.annotations.RequirePermissionAspect;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class PermissionAutoConfigurationTest {

    private final WebApplicationContextRunner runner = new WebApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(PermissionAutoConfiguration.class));

    @Test
    void permissionAspectIsRegisteredEvenWhenNoCheckerIsProvided() {
        runner.run(context -> {
            assertThat(context).hasSingleBean(RequirePermissionAspect.class);
            assertThat(context).doesNotHaveBean(com.metawebthree.common.auth.TokenBlacklistService.class);
        });
    }

    @Test
    void permissionAspectIsAlsoRegisteredWhenAServiceCheckerIsProvided() {
        runner.withBean(PermissionChecker.class, () -> mock(PermissionChecker.class))
                .run(context -> assertThat(context).hasSingleBean(RequirePermissionAspect.class));
    }

    @Test
    void customPermissionAspectOverridesTheCommonDefault() {
        RequirePermissionAspect custom = mock(RequirePermissionAspect.class);
        runner.withBean(PermissionChecker.class, () -> mock(PermissionChecker.class))
                .withBean(RequirePermissionAspect.class, () -> custom)
                .run(context -> assertThat(context.getBean(RequirePermissionAspect.class)).isSameAs(custom));
    }
}
