package com.metawebthree.common.autoconfigure;

import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.web.reactive.function.client.WebClient;

import static org.assertj.core.api.Assertions.assertThat;

class CommonReactiveClientAutoConfigurationTest {

    private final ApplicationContextRunner runner = new ApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(CommonReactiveClientAutoConfiguration.class));

    @Test
    void createsDefaultWebClientWhenWebFluxIsAvailable() {
        runner.run(context -> assertThat(context).hasSingleBean(WebClient.class));
    }

    @Test
    void preservesServiceProvidedWebClient() {
        WebClient custom = WebClient.builder().build();
        runner.withBean(WebClient.class, () -> custom)
                .run(context -> assertThat(context.getBean(WebClient.class)).isSameAs(custom));
    }
}
