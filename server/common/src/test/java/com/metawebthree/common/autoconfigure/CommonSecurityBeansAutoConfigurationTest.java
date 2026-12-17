package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.auth.TokenBlacklistService;
import com.metawebthree.common.utils.UserJwtUtil;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ReactiveWebApplicationContextRunner;
import org.springframework.data.redis.core.StringRedisTemplate;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class CommonSecurityBeansAutoConfigurationTest {

    private final ReactiveWebApplicationContextRunner runner = new ReactiveWebApplicationContextRunner()
        .withConfiguration(AutoConfigurations.of(CommonSecurityBeansAutoConfiguration.class))
        .withBean(StringRedisTemplate.class, () -> mock(StringRedisTemplate.class));

    @Test
    void securityBeansAreAvailableInReactiveApplications() {
        runner.run(context -> {
            assertThat(context).hasSingleBean(TokenBlacklistService.class);
            assertThat(context).hasSingleBean(UserJwtUtil.class);
        });
    }

}
