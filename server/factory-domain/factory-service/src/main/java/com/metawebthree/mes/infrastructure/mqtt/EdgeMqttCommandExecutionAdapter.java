package com.metawebthree.mes.infrastructure.mqtt;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.mes.application.scada.MqttCommandAckIngestService;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.paho.client.mqttv3.IMqttDeliveryToken;
import org.eclipse.paho.client.mqttv3.MqttCallbackExtended;
import org.eclipse.paho.client.mqttv3.MqttClient;
import org.eclipse.paho.client.mqttv3.MqttConnectOptions;
import org.eclipse.paho.client.mqttv3.MqttException;
import org.eclipse.paho.client.mqttv3.MqttMessage;
import org.eclipse.paho.client.mqttv3.persist.MqttDefaultFilePersistence;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.Objects;

@Slf4j
public class EdgeMqttCommandExecutionAdapter implements AutoCloseable {

    private final MqttClient client;
    private final ObjectMapper objectMapper;
    private final CommandExecutionJournal journal;
    private final CommandExecutor executor;
    private final String equipmentCode;
    private final String commandTopic;
    private final String acknowledgementTopic;
    private final String username;
    private final String password;

    public EdgeMqttCommandExecutionAdapter(
            String brokerUrl,
            String clientId,
            String persistenceDirectory,
            String topicPrefix,
            String equipmentCode,
            ObjectMapper objectMapper,
            CommandExecutionJournal journal,
            CommandExecutor executor) {
        this(brokerUrl, clientId, persistenceDirectory, topicPrefix, equipmentCode,
                objectMapper, journal, executor, null, null);
    }

    public EdgeMqttCommandExecutionAdapter(
            String brokerUrl,
            String clientId,
            String persistenceDirectory,
            String topicPrefix,
            String equipmentCode,
            ObjectMapper objectMapper,
            CommandExecutionJournal journal,
            CommandExecutor executor,
            String username,
            String password) {
        try {
            this.client = new MqttClient(
                    requireText(brokerUrl, "brokerUrl"),
                    requireText(clientId, "clientId"),
                    new MqttDefaultFilePersistence(requireText(persistenceDirectory, "persistenceDirectory")));
        } catch (MqttException exception) {
            throw new IllegalStateException("Unable to create edge MQTT client", exception);
        }
        this.objectMapper = Objects.requireNonNull(objectMapper);
        this.journal = Objects.requireNonNull(journal);
        this.executor = Objects.requireNonNull(executor);
        this.equipmentCode = requireText(equipmentCode, "equipmentCode");
        this.username = username;
        this.password = password;
        String normalizedPrefix = requireText(topicPrefix, "topicPrefix");
        String prefix = normalizedPrefix.endsWith("/") ? normalizedPrefix : normalizedPrefix + "/";
        this.commandTopic = prefix + this.equipmentCode + "/command";
        this.acknowledgementTopic = prefix + this.equipmentCode + "/command/ack";
    }

    public void start() {
        if (client.isConnected()) return;
        MqttConnectOptions options = new MqttConnectOptions();
        options.setCleanSession(false);
        options.setAutomaticReconnect(true);
        options.setConnectionTimeout(10);
        if (username != null && !username.isBlank()) options.setUserName(username);
        if (password != null && !password.isBlank()) options.setPassword(password.toCharArray());
        client.setCallback(new MqttCallbackExtended() {
            @Override
            public void connectComplete(boolean reconnect, String serverURI) {
                try {
                    client.subscribe(commandTopic, 1);
                } catch (MqttException exception) {
                    throw new IllegalStateException("Unable to subscribe to device commands", exception);
                }
            }

            @Override
            public void connectionLost(Throwable cause) {
                log.warn("Edge MQTT connection lost for equipmentCode={}", equipmentCode, cause);
            }

            @Override
            public void messageArrived(String topic, MqttMessage message) {
                processMessage(topic, new String(message.getPayload(), StandardCharsets.UTF_8));
            }

            @Override
            public void deliveryComplete(IMqttDeliveryToken token) {
            }
        });
        try {
            client.connect(options);
        } catch (MqttException exception) {
            throw new IllegalStateException("Unable to start edge MQTT command adapter", exception);
        }
    }

    private synchronized void processMessage(String topic, String payload) {
        if (!commandTopic.equals(topic)) return;
        try {
            MqttCommandPublisher.CommandEnvelope command =
                    objectMapper.readValue(payload, MqttCommandPublisher.CommandEnvelope.class);
            validate(command);
            String fingerprint = fingerprint(command);
            CommandExecutionJournal.Entry existing = journal.find(command.commandCode());
            if (existing != null) {
                if (!fingerprint.equals(existing.commandFingerprint())) {
                    throw new SecurityException("Command code was reused with a different command payload");
                }
                if ("IN_PROGRESS".equals(existing.status())) {
                    existing = new CommandExecutionJournal.Entry(
                            command.commandCode(),
                            equipmentCode,
                            fingerprint,
                            "FAILED",
                            "Execution outcome unknown after restart; command was not executed again");
                    journal.save(existing);
                }
                publishAcknowledgement(existing);
                return;
            }
            journal.save(new CommandExecutionJournal.Entry(
                    command.commandCode(), equipmentCode, fingerprint, "IN_PROGRESS", "Execution started"));
            CommandExecutionJournal.Entry result;
            try {
                String resultMessage = executor.execute(command);
                result = new CommandExecutionJournal.Entry(
                        command.commandCode(), equipmentCode, fingerprint, "EXECUTED", resultMessage);
            } catch (Exception exception) {
                result = new CommandExecutionJournal.Entry(
                        command.commandCode(), equipmentCode, fingerprint, "FAILED", exception.getMessage());
            }
            journal.save(result);
            publishAcknowledgement(result);
        } catch (Exception exception) {
            log.error("Rejected or failed edge command for equipmentCode={}", equipmentCode, exception);
        }
    }

    private String fingerprint(MqttCommandPublisher.CommandEnvelope command) throws Exception {
        byte[] digest = MessageDigest.getInstance("SHA-256").digest(objectMapper.writeValueAsBytes(command));
        return HexFormat.of().formatHex(digest);
    }

    private void validate(MqttCommandPublisher.CommandEnvelope command) {
        if (command == null
                || command.protocolVersion() != 1
                || !equipmentCode.equals(command.equipmentCode())
                || command.commandCode() == null
                || command.commandCode().isBlank()
                || command.commandType() == null
                || command.commandType().isBlank()) {
            throw new IllegalArgumentException("Invalid SCADA command envelope");
        }
    }

    private void publishAcknowledgement(CommandExecutionJournal.Entry entry) throws Exception {
        MqttCommandAckIngestService.CommandAcknowledgement acknowledgement =
                new MqttCommandAckIngestService.CommandAcknowledgement(
                        1,
                        entry.commandCode(),
                        equipmentCode,
                        entry.status().equals("EXECUTED") ? "EXECUTED" : "FAILED",
                        entry.resultMessage());
        byte[] payload = objectMapper.writeValueAsBytes(acknowledgement);
        MqttMessage message = new MqttMessage(payload);
        message.setQos(1);
        message.setRetained(false);
        client.publish(acknowledgementTopic, message);
    }

    private String requireText(String value, String field) {
        if (value == null || value.isBlank()) throw new IllegalArgumentException(field + " is required");
        return value.trim();
    }

    @Override
    public void close() {
        try {
            if (client.isConnected()) client.disconnect();
            client.close();
        } catch (MqttException exception) {
            log.warn("Failed to close edge MQTT command adapter for equipmentCode={}", equipmentCode, exception);
        }
    }

    @FunctionalInterface
    public interface CommandExecutor {
        String execute(MqttCommandPublisher.CommandEnvelope command) throws Exception;
    }
}
