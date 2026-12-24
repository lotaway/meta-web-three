package com.metawebthree.common.cloud;

import org.apache.curator.x.discovery.ServiceDiscovery;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ReactiveWebApplicationContextRunner;
import org.springframework.cloud.zookeeper.discovery.ZookeeperDiscoveryProperties;
import org.springframework.cloud.zookeeper.discovery.ZookeeperInstance;
import org.springframework.cloud.zookeeper.discovery.reactive.ZookeeperReactiveDiscoveryClient;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class FaultTolerantZookeeperDiscoveryConfigTest {

    private final ReactiveWebApplicationContextRunner runner = new ReactiveWebApplicationContextRunner()
            .withBean(ServiceDiscovery.class, () -> mock(ServiceDiscovery.class))
            .withBean(ZookeeperDiscoveryProperties.class, () -> mock(ZookeeperDiscoveryProperties.class));

    @Test
    void discoveryClientIsDisabledByDefault() {
        runner.withConfiguration(AutoConfigurations.of(FaultTolerantZookeeperDiscoveryConfig.class))
                .run(context -> assertThat(context).doesNotHaveBean(ZookeeperReactiveDiscoveryClient.class));
    }

    @Test
    void discoveryClientReplacesSpringCloudDefaultAfterExplicitOptIn() {
        runner.withPropertyValues(
                        "meta.common.discovery.zookeeper.enabled=true",
                        "spring.cloud.discovery.enabled=true",
                        "spring.cloud.discovery.reactive.enabled=true",
                        "spring.cloud.zookeeper.enabled=true",
                        "spring.cloud.zookeeper.discovery.enabled=true")
                .withConfiguration(AutoConfigurations.of(
                        FaultTolerantZookeeperDiscoveryConfig.class,
                        org.springframework.cloud.zookeeper.discovery.reactive.ZookeeperReactiveDiscoveryClientConfiguration.class))
                .run(context -> {
                    assertThat(context).hasSingleBean(ZookeeperReactiveDiscoveryClient.class);
                    assertThat(context.getBean(ZookeeperReactiveDiscoveryClient.class))
                            .isInstanceOf(FaultTolerantZookeeperDiscoveryClient.class);
                });
    }
    @Test
    void respectsSpringCloudReactiveDiscoveryDisableSwitch() {
        runner.withPropertyValues(
                        "meta.common.discovery.zookeeper.enabled=true",
                        "spring.cloud.discovery.enabled=true",
                        "spring.cloud.discovery.reactive.enabled=false",
                        "spring.cloud.zookeeper.enabled=true",
                        "spring.cloud.zookeeper.discovery.enabled=true")
                .withConfiguration(AutoConfigurations.of(FaultTolerantZookeeperDiscoveryConfig.class))
                .run(context -> assertThat(context).doesNotHaveBean(ZookeeperReactiveDiscoveryClient.class));
    }

}
