package com.metawebthree.mes.infrastructure.mqtt;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.paho.client.mqttv3.*;
import org.eclipse.paho.client.mqttv3.MqttCallbackExtended;
import org.eclipse.paho.client.mqttv3.persist.MemoryPersistence;
import org.eclipse.paho.client.mqttv3.persist.MqttDefaultFilePersistence;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.function.BiConsumer;

@Slf4j
public class MqttTelemetrySubscriber {

    private final String brokerUrl;
    private final String clientId;
    private final String topicPrefix;
    private final boolean enabled;
    private final boolean cleanSession;
    private final String persistenceDirectory;
    private List<String> topicFilters;
    private MqttClient client;
    private BiConsumer<String, String> messageHandler;

    public MqttTelemetrySubscriber(String brokerUrl, String clientId, String topicPrefix, boolean enabled) {
        this(brokerUrl, clientId, topicPrefix, enabled, true, "./data/mqtt");
    }

    public MqttTelemetrySubscriber(String brokerUrl, String clientId, String topicPrefix,
                                   boolean enabled, boolean cleanSession, String persistenceDirectory) {
        if (!cleanSession && (clientId == null || clientId.isBlank())) {
            throw new IllegalArgumentException("A stable MQTT client ID is required for persistent sessions");
        }
        this.brokerUrl = brokerUrl;
        this.clientId = clientId;
        this.topicPrefix = topicPrefix;
        this.enabled = enabled;
        this.cleanSession = cleanSession;
        this.persistenceDirectory = persistenceDirectory;
        this.topicFilters = List.of(topicPrefix + "+/telemetry");
    }

    public void setTopicFilters(List<String> topicFilters) {
        if (topicFilters != null && !topicFilters.isEmpty()) this.topicFilters = topicFilters;
    }

    public void setMessageHandler(BiConsumer<String, String> handler) {
        this.messageHandler = handler;
    }

    public void connect() {
        if (!enabled) {
            log.info("MQTT subscriber is disabled");
            return;
        }
        try {
            MqttClientPersistence persistence = cleanSession
                ? new MemoryPersistence()
                : new MqttDefaultFilePersistence(persistenceDirectory);
            if (client != null && client.isConnected()) return;
            client = new MqttClient(brokerUrl, clientId, persistence);
            client.setManualAcks(true);
            client.setCallback(new MqttCallbackExtended() {
                @Override
                public void connectComplete(boolean reconnect, String serverURI) {
                    if (!reconnect) return;
                    try {
                        subscribeToTopics();
                        log.info("MQTT subscriber reconnected to {} and restored subscriptions {}", serverURI, topicFilters);
                    } catch (MqttException e) {
                        log.error("Failed to restore MQTT subscriptions after reconnect", e);
                    }
                }

                @Override
                public void connectionLost(Throwable cause) {
                    log.warn("MQTT subscriber connection lost for {}", brokerUrl, cause);
                }

                @Override
                public void messageArrived(String topic, MqttMessage message) {
                }

                @Override
                public void deliveryComplete(IMqttDeliveryToken token) {
                }
            });
            MqttConnectOptions opts = new MqttConnectOptions();
            opts.setCleanSession(cleanSession);
            opts.setAutomaticReconnect(true);
            opts.setConnectionTimeout(30);
            opts.setKeepAliveInterval(60);
            client.connect(opts);
            subscribeToTopics();
            log.info("MQTT subscriber connected to {} subscribed to {}", brokerUrl, topicFilters);
        } catch (MqttException e) {
            closeAfterConnectionFailure(e);
            throw new IllegalStateException("MQTT subscriber connection failed for " + brokerUrl, e);
        }
    }

    private void subscribeToTopics() throws MqttException {
        for (String topicFilter : topicFilters) {
            client.subscribe(topicFilter, this::handleMessage);
        }
    }

    private void closeAfterConnectionFailure(MqttException error) {
        if (client == null) return;
        try {
            client.close();
        } catch (MqttException closeException) {
            error.addSuppressed(closeException);
        } finally {
            client = null;
        }
    }

    private void handleMessage(String topic, MqttMessage message) throws Exception {
        if (messageHandler == null) throw new IllegalStateException("MQTT telemetry message handler is not registered");
        String payload = new String(message.getPayload(), StandardCharsets.UTF_8);
        log.debug("MQTT received from {}: {} bytes", topic, payload.length());
        messageHandler.accept(topic, payload);
        if (message.getQos() > 0) {
            client.messageArrivedComplete(message.getId(), message.getQos());
        }
    }

    public void disconnect() {
        if (client == null) return;
        try {
            if (client.isConnected()) {
                client.disconnect();
            }
            client.close();
        } catch (MqttException e) {
            log.warn("MQTT disconnect failed", e);
        } finally {
            client = null;
        }
    }
}
