package com.metawebthree.mes.infrastructure.mqtt;

import lombok.extern.slf4j.Slf4j;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.eclipse.paho.client.mqttv3.MqttClient;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Slf4j
@Configuration
public class MqttConfig {

    @Value("${mqtt.broker.url:tcp://localhost:1883}")
    private String brokerUrl;

    @Value("${mqtt.client.id:}")
    private String configuredClientId;

    @Value("${mqtt.topic.prefix:mes/equipment/}")
    private String topicPrefix;

    @Value("${mqtt.enabled:false}")
    private boolean enabled;

    @Value("${mqtt.clean-session:true}")
    private boolean cleanSession;

    @Value("${mqtt.persistence-dir:./data/mqtt}")
    private String persistenceDirectory;

    @Bean
    public MqttTelemetrySubscriber mqttTelemetrySubscriber() {
        return new MqttTelemetrySubscriber(
            brokerUrl, resolveClientId(), topicPrefix, enabled, cleanSession, persistenceDirectory);
    }

    @Bean
    public MqttCommandPublisher mqttCommandPublisher(ObjectMapper objectMapper) {
        return new MqttCommandPublisher(
            brokerUrl, resolveClientId() + "-cmd", topicPrefix, enabled, objectMapper);
    }

    @Bean
    public MqttCommandAckSubscriber mqttCommandAckSubscriber() {
        return new MqttCommandAckSubscriber(
            brokerUrl,
            resolveClientId() + "-ack",
            topicPrefix + "+/command/ack",
            enabled,
            cleanSession,
            persistenceDirectory + "/command-ack");
    }

    private String resolveClientId() {
        if (configuredClientId != null && !configuredClientId.isBlank()) return configuredClientId;
        if (enabled && !cleanSession) {
            throw new IllegalStateException("mqtt.client.id must be configured when mqtt.clean-session=false");
        }
        return MqttClient.generateClientId();
    }
}
