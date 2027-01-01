package com.metawebthree.mes.infrastructure.mqtt;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.mes.domain.entity.scada.DeviceCommand;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.paho.client.mqttv3.*;
import org.eclipse.paho.client.mqttv3.persist.MemoryPersistence;

import java.nio.charset.StandardCharsets;

@Slf4j
public class MqttCommandPublisher {

    private final String brokerUrl;
    private final String clientId;
    private final String topicPrefix;
    private final boolean enabled;
    private final ObjectMapper objectMapper;
    private MqttAsyncClient client;

    public MqttCommandPublisher(String brokerUrl, String clientId, String topicPrefix, boolean enabled) {
        this(brokerUrl, clientId, topicPrefix, enabled, new ObjectMapper().findAndRegisterModules());
    }

    public MqttCommandPublisher(String brokerUrl, String clientId, String topicPrefix,
                                boolean enabled, ObjectMapper objectMapper) {
        this.brokerUrl = brokerUrl;
        this.clientId = clientId;
        this.topicPrefix = topicPrefix;
        this.enabled = enabled;
        this.objectMapper = objectMapper;
    }

    public boolean isEnabled() {
        return enabled;
    }

    public void connect() {
        if (!enabled) return;
        try {
            client = new MqttAsyncClient(brokerUrl, clientId, new MemoryPersistence());
            MqttConnectOptions opts = new MqttConnectOptions();
            opts.setCleanSession(true);
            opts.setAutomaticReconnect(true);
            client.connect(opts).waitForCompletion(5000);
            log.info("MQTT publisher connected to {}", brokerUrl);
        } catch (MqttException e) {
            if (client != null) {
                try {
                    client.close();
                } catch (MqttException closeException) {
                    e.addSuppressed(closeException);
                } finally {
                    client = null;
                }
            }
            throw new IllegalStateException("MQTT publisher connection failed for " + brokerUrl, e);
        }
    }

    public boolean isConnected() {
        return client != null && client.isConnected();
    }

    public boolean publish(DeviceCommand command) {
        String equipmentCode = command.getEquipmentCode();
        if (!enabled || client == null || !client.isConnected()) {
            log.warn("MQTT not available, command {} not sent to {}", command.getCommandCode(), equipmentCode);
            return false;
        }
        try {
            String topic = topicPrefix + equipmentCode + "/command";
            CommandEnvelope envelope = new CommandEnvelope(
                1,
                command.getCommandCode(),
                equipmentCode,
                command.getCommandType() != null ? command.getCommandType().name() : null,
                command.getPayload(),
                command.getCreatedAt() != null ? command.getCreatedAt().toString() : null);
            String payload = objectMapper.writeValueAsString(envelope);
            MqttMessage message = new MqttMessage(payload.getBytes(StandardCharsets.UTF_8));
            message.setQos(1);
            message.setRetained(false);
            IMqttDeliveryToken deliveryToken = client.publish(topic, message);
            deliveryToken.waitForCompletion(5000);
            log.info("MQTT broker acknowledged command {} on {}", command.getCommandCode(), topic);
            return true;
        } catch (MqttException | JsonProcessingException e) {
            throw new IllegalStateException("MQTT publish failed for command " + command.getCommandCode(), e);
        }
    }

    public record CommandEnvelope(
        int protocolVersion,
        String commandCode,
        String equipmentCode,
        String commandType,
        String payload,
        String createdAt
    ) {
    }

    public void disconnect() {
        if (client == null) return;
        try {
            if (client.isConnected()) {
                client.disconnect().waitForCompletion(5000);
            }
            client.close();
        } catch (MqttException e) {
            log.warn("MQTT disconnect failed", e);
        } finally {
            client = null;
        }
    }
}
