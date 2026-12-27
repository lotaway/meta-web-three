package com.metawebthree.mes.infrastructure.telemetry;

import com.metawebthree.mes.application.telemetry.TelemetrySourceIngestService;
import com.metawebthree.mes.application.telemetry.port.TelemetryFailureRecorder;
import com.metawebthree.mes.domain.service.scada.ScadaDomainService;
import com.metawebthree.mes.domain.telemetry.TelemetryMappingProperties;
import com.metawebthree.mes.infrastructure.mqtt.MqttTelemetrySubscriber;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

/**
 * Verifies the bean-registration contract after removing @Service from
 * TelemetrySourceIngestService: enabling either source must produce exactly
 * one ingest service bean (no BeanDefinitionOverrideException, no duplicate).
 */
class TelemetrySourceConfigTest {

    private final ApplicationContextRunner runner = new ApplicationContextRunner()
        .withUserConfiguration(Stubs.class, TelemetrySourceConfig.class);

    @Test
    void noIngestServiceWhenAllSourcesDisabled() {
        runner.run(context -> assertThat(context).doesNotHaveBean(TelemetrySourceIngestService.class));
    }

    @Test
    void exactlyOneIngestServiceWhenMqttEnabled() {
        runner.withPropertyValues("mqtt.enabled=true")
            .run(context -> {
                assertThat(context).hasNotFailed();
                assertThat(context).getBeans(TelemetrySourceIngestService.class).hasSize(1);
                assertThat(context).getBeans(TelemetryMappingProperties.class).hasSize(1);
            });
    }

    @Test
    void exactlyOneIngestServiceWhenSimulatedEnabled() {
        runner.withPropertyValues("mes.telemetry.simulated.enabled=true")
            .run(context -> {
                assertThat(context).hasNotFailed();
                assertThat(context).getBeans(TelemetrySourceIngestService.class).hasSize(1);
            });
    }

    @Configuration
    static class Stubs {
        @Bean
        MqttTelemetrySubscriber mqttTelemetrySubscriber() {
            return mock(MqttTelemetrySubscriber.class);
        }

        @Bean
        ScadaDomainService scadaDomainService() {
            return mock(ScadaDomainService.class);
        }

        @Bean
        TelemetryFailureRecorder telemetryFailureRecorder() {
            return mock(TelemetryFailureRecorder.class);
        }
    }
}
