package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.auth.TokenBlacklistService;
import com.metawebthree.common.utils.UserJwtUtil;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ReactiveWebApplicationContextRunner;

import static org.assertj.core.api.Assertions.assertThat;

class CommonSecurityBeansAutoConfigurationTest {

    private final ReactiveWebApplicationContextRunner runner = new ReactiveWebApplicationContextRunner()
        .withConfiguration(AutoConfigurations.of(CommonSecurityBeansAutoConfiguration.class));

    @Test
    void sharedSecurityBeansAreAvailableWithoutRedis() {
        runner.run(context -> {
            assertThat(context).hasSingleBean(UserJwtUtil.class);
            assertThat(context).doesNotHaveBean(TokenBlacklistService.class);
        });
    }
}
