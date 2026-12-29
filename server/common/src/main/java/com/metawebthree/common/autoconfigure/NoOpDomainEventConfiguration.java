package com.metawebthree.common.autoconfigure;

import java.util.Map;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.event.DomainEventPublisher;

@AutoConfiguration
@ConditionalOnProperty(prefix = "meta.common.features.domain-event", name = "no-op-enabled", havingValue = "true")
@ConditionalOnProperty(prefix = "meta.common.storage.kafka", name = "enabled", havingValue = "false", matchIfMissing = true)
public class NoOpDomainEventConfiguration {

    @Bean
    @ConditionalOnMissingBean(DomainEventPublisher.class)
    public DomainEventPublisher noOpDomainEventPublisher() {
        return new DomainEventPublisher() {
            @Override
            public void publish(String eventType, Map<String, Object> data) {
            }
        };
    }
}
