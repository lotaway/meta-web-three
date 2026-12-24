package com.metawebthree.common.cloud;

import lombok.extern.slf4j.Slf4j;
import org.apache.curator.x.discovery.ServiceDiscovery;
import org.springframework.cloud.client.ServiceInstance;
import org.springframework.cloud.zookeeper.discovery.ZookeeperDiscoveryProperties;
import org.springframework.cloud.zookeeper.discovery.ZookeeperInstance;
import org.springframework.cloud.zookeeper.discovery.dependency.ZookeeperDependencies;
import org.springframework.cloud.zookeeper.discovery.reactive.ZookeeperReactiveDiscoveryClient;
import reactor.core.publisher.Flux;

@Slf4j
public class FaultTolerantZookeeperDiscoveryClient extends ZookeeperReactiveDiscoveryClient {

    public FaultTolerantZookeeperDiscoveryClient(
            ServiceDiscovery<ZookeeperInstance> serviceDiscovery,
            ZookeeperDependencies zookeeperDependencies,
            ZookeeperDiscoveryProperties discoveryProperties) {
        super(serviceDiscovery, zookeeperDependencies, discoveryProperties);
    }

    @Override
    public Flux<ServiceInstance> getInstances(String serviceId) {
        return Flux.defer(() -> super.getInstances(serviceId))
                .onErrorResume(throwable -> {
                    log.warn("Failed to discover instances for service '{}'; returning an empty result",
                            serviceId, throwable);
                    return Flux.empty();
                });
    }

    @Override
    public Flux<String> getServices() {
        return Flux.defer(super::getServices)
                .onErrorResume(throwable -> {
                    log.warn("Failed to enumerate Zookeeper services; returning an empty result", throwable);
                    return Flux.empty();
                });
    }
}
