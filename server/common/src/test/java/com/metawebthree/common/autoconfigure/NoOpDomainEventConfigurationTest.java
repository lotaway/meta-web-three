package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.event.DomainEventPublisher;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;

import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class NoOpDomainEventConfigurationTest {

    private final ApplicationContextRunner runner = new ApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(NoOpDomainEventConfiguration.class));

    @Test
    void noOpPublisherIsDisabledByDefault() {
        runner.run(context -> assertThat(context).doesNotHaveBean(DomainEventPublisher.class));
    }

    @Test
    void noOpPublisherCanBeEnabledExplicitly() {
        runner.withPropertyValues("meta.common.features.domain-event.no-op-enabled=true")
                .run(context -> {
                    DomainEventPublisher publisher = context.getBean(DomainEventPublisher.class);
                    publisher.publish("test", Map.of("value", "test"));
                });
    }

    @Test
    void customPublisherOverridesNoOpPublisher() {
        DomainEventPublisher custom = mock(DomainEventPublisher.class);
        runner.withPropertyValues("meta.common.features.domain-event.no-op-enabled=true")
                .withBean(DomainEventPublisher.class, () -> custom)
                .run(context -> assertThat(context.getBean(DomainEventPublisher.class)).isSameAs(custom));
    }
}
