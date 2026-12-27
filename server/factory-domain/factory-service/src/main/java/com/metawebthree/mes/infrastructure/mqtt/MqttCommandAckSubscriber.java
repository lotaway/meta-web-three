package com.metawebthree.mes.infrastructure.mqtt;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.paho.client.mqttv3.*;
import org.eclipse.paho.client.mqttv3.persist.MemoryPersistence;
import org.eclipse.paho.client.mqttv3.persist.MqttDefaultFilePersistence;

import java.nio.charset.StandardCharsets;
import java.util.function.BiConsumer;

@Slf4j
public class MqttCommandAckSubscriber {

    private final String brokerUrl;
    private final String clientId;
    private final String topicFilter;
    private final boolean enabled;
    private final boolean cleanSession;
    private final String persistenceDirectory;
    private MqttClient client;
    private BiConsumer<String, String> messageHandler;

    public MqttCommandAckSubscriber(String brokerUrl, String clientId, String topicFilter,
                                    boolean enabled, boolean cleanSession, String persistenceDirectory) {
        if (!cleanSession && (clientId == null || clientId.isBlank())) {
            throw new IllegalArgumentException("A stable MQTT command acknowledgement client ID is required");
        }
        this.brokerUrl = brokerUrl;
        this.clientId = clientId;
        this.topicFilter = topicFilter;
        this.enabled = enabled;
        this.cleanSession = cleanSession;
        this.persistenceDirectory = persistenceDirectory;
    }

    public void setMessageHandler(BiConsumer<String, String> messageHandler) {
        this.messageHandler = messageHandler;
    }

    public void connect() {
        if (!enabled) return;
        if (client != null) return;
        try {
            MqttClientPersistence persistence = cleanSession
                ? new MemoryPersistence()
                : new MqttDefaultFilePersistence(persistenceDirectory);
            client = new MqttClient(brokerUrl, clientId, persistence);
            client.setManualAcks(true);
            client.setCallback(new MqttCallbackExtended() {
                @Override
                public void connectComplete(boolean reconnect, String serverURI) {
                    if (!reconnect) return;
                    try {
                        subscribe();
                        log.info("MQTT command acknowledgement subscriber restored {}", topicFilter);
                    } catch (MqttException e) {
                        log.error("Failed to restore MQTT command acknowledgement subscription", e);
                    }
                }

                @Override
                public void connectionLost(Throwable cause) {
                    log.warn("MQTT command acknowledgement connection lost for {}", brokerUrl, cause);
                }

                @Override
                public void messageArrived(String topic, MqttMessage message) {
                }

                @Override
                public void deliveryComplete(IMqttDeliveryToken token) {
                }
            });
            MqttConnectOptions options = new MqttConnectOptions();
            options.setCleanSession(cleanSession);
            options.setAutomaticReconnect(true);
            options.setConnectionTimeout(30);
            options.setKeepAliveInterval(60);
            client.connect(options);
            subscribe();
            log.info("MQTT command acknowledgement subscriber connected to {} on {}", brokerUrl, topicFilter);
        } catch (MqttException e) {
            closeAfterConnectionFailure(e);
            throw new IllegalStateException("MQTT command acknowledgement subscriber connection failed", e);
        }
    }

    private void subscribe() throws MqttException {
        if (messageHandler == null) {
            throw new IllegalStateException("MQTT command acknowledgement handler is not registered");
        }
        client.subscribe(topicFilter, 1, this::handleMessage);
    }

    private void handleMessage(String topic, MqttMessage message) throws Exception {
        if (messageHandler == null) {
            throw new IllegalStateException("MQTT command acknowledgement handler is not registered");
        }
        String payload = new String(message.getPayload(), StandardCharsets.UTF_8);
        messageHandler.accept(topic, payload);
        if (message.getQos() > 0) {
            client.messageArrivedComplete(message.getId(), message.getQos());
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

    public void disconnect() {
        if (client == null) return;
        try {
            if (client.isConnected()) client.disconnect();
            client.close();
        } catch (MqttException e) {
            log.warn("MQTT command acknowledgement disconnect failed", e);
        } finally {
            client = null;
        }
    }
}
