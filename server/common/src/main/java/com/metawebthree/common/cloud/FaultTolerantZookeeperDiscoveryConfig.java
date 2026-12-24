package com.metawebthree.common.cloud;

import org.springframework.boot.autoconfigure.condition.ConditionalOnBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.cloud.client.discovery.ReactiveDiscoveryClient;
import org.springframework.cloud.zookeeper.discovery.reactive.ZookeeperReactiveDiscoveryClient;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.REACTIVE)
@ConditionalOnProperty(prefix = "meta.common.discovery.zookeeper", name = "enabled", havingValue = "true")
@ConditionalOnBean(ZookeeperReactiveDiscoveryClient.class)
public class FaultTolerantZookeeperDiscoveryConfig {

    @Bean
    public ReactiveDiscoveryClient faultTolerantZookeeperDiscoveryClient(
            ZookeeperReactiveDiscoveryClient zookeeperReactiveDiscoveryClient) {
        return new FaultTolerantZookeeperDiscoveryClient(zookeeperReactiveDiscoveryClient);
    }
}
