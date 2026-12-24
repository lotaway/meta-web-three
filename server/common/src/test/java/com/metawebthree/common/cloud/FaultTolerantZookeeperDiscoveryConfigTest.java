package com.metawebthree.common.cloud;

import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.runner.ReactiveWebApplicationContextRunner;
import org.springframework.cloud.zookeeper.discovery.reactive.ZookeeperReactiveDiscoveryClient;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class FaultTolerantZookeeperDiscoveryConfigTest {

    private final ReactiveWebApplicationContextRunner runner = new ReactiveWebApplicationContextRunner()
            .withBean(ZookeeperReactiveDiscoveryClient.class, () -> mock(ZookeeperReactiveDiscoveryClient.class))
            .withUserConfiguration(FaultTolerantZookeeperDiscoveryConfig.class);

    @Test
    void discoveryWrapperIsDisabledByDefault() {
        runner.run(context -> assertThat(context).doesNotHaveBean("faultTolerantZookeeperDiscoveryClient"));
    }

    @Test
    void discoveryWrapperRequiresExplicitOptIn() {
        runner.withPropertyValues("meta.common.discovery.zookeeper.enabled=true")
                .run(context -> assertThat(context).hasBean("faultTolerantZookeeperDiscoveryClient"));
    }
}
