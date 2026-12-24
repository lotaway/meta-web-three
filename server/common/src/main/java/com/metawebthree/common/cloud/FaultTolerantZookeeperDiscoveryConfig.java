package com.metawebthree.common.cloud;

import org.apache.curator.x.discovery.ServiceDiscovery;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.cloud.zookeeper.discovery.ZookeeperDependencies;
import org.springframework.cloud.zookeeper.discovery.ZookeeperDiscoveryProperties;
import org.springframework.cloud.zookeeper.discovery.ZookeeperInstance;
import org.springframework.cloud.zookeeper.discovery.reactive.ZookeeperReactiveDiscoveryClient;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@AutoConfiguration(beforeName = "org.springframework.cloud.zookeeper.discovery.reactive.ZookeeperReactiveDiscoveryClientConfiguration")
@ConditionalOnClass(name = "org.springframework.cloud.zookeeper.discovery.reactive.ZookeeperReactiveDiscoveryClient")
public class FaultTolerantZookeeperDiscoveryConfig {

    @Configuration(proxyBeanMethods = false)
    @ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.REACTIVE)
    @ConditionalOnProperty(prefix = "meta.common.discovery.zookeeper", name = "enabled", havingValue = "true")
    @ConditionalOnBean(ServiceDiscovery.class)
    static class ReactiveDiscovery {

        @Bean
        @ConditionalOnMissingBean(ZookeeperReactiveDiscoveryClient.class)
        ZookeeperReactiveDiscoveryClient zookeeperReactiveDiscoveryClient(
                ServiceDiscovery<ZookeeperInstance> serviceDiscovery,
                ZookeeperDependencies zookeeperDependencies,
                ZookeeperDiscoveryProperties discoveryProperties) {
            return new FaultTolerantZookeeperDiscoveryClient(
                    serviceDiscovery, zookeeperDependencies, discoveryProperties);
        }
    }
}
