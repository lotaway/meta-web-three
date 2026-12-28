package com.metawebthree.mes.application.scada;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.mes.domain.service.scada.ScadaDomainService;
import com.metawebthree.mes.infrastructure.mqtt.MqttCommandAckSubscriber;
import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.util.Locale;

@Slf4j
@Service
public class MqttCommandAckIngestService {

    private static final String ACK_SUFFIX = "/command/ack";

    private final MqttCommandAckSubscriber subscriber;
    private final ObjectMapper objectMapper;
    private final ScadaDomainService scadaDomainService;
    private final String topicPrefix;

    public MqttCommandAckIngestService(MqttCommandAckSubscriber subscriber, ObjectMapper objectMapper,
                                       ScadaDomainService scadaDomainService,
                                       @Value("${mqtt.topic.prefix:mes/equipment/}") String topicPrefix) {
        this.subscriber = subscriber;
        this.objectMapper = objectMapper;
        this.scadaDomainService = scadaDomainService;
        this.topicPrefix = topicPrefix;
    }

    @PostConstruct
    public void start() {
        subscriber.setMessageHandler(this::handleMessage);
        subscriber.connect();
    }

    @PreDestroy
    public void stop() {
        subscriber.disconnect();
    }

    private void handleMessage(String topic, String payload) {
        CommandAcknowledgement acknowledgement;
        boolean success;
        try {
            acknowledgement = objectMapper.readValue(payload, CommandAcknowledgement.class);
            if (acknowledgement == null || acknowledgement.protocolVersion() != 1
                || acknowledgement.commandCode() == null || acknowledgement.commandCode().isBlank()
                || acknowledgement.equipmentCode() == null || acknowledgement.equipmentCode().isBlank()
                || acknowledgement.status() == null || acknowledgement.status().isBlank()) {
                throw new IllegalArgumentException("MQTT command acknowledgement is missing required identity fields");
            }
            String topicEquipmentCode = equipmentCodeFromTopic(topic);
            if (!topicEquipmentCode.equals(acknowledgement.equipmentCode())) {
                throw new SecurityException("MQTT acknowledgement equipment does not match its topic");
            }
            success = switch (acknowledgement.status().toUpperCase(Locale.ROOT)) {
                case "EXECUTED" -> true;
                case "FAILED" -> false;
                default -> throw new IllegalArgumentException("Unsupported command acknowledgement status");
            };
        } catch (JsonProcessingException | IllegalArgumentException | SecurityException e) {
            log.error("Rejected invalid MQTT command acknowledgement from {}", topic, e);
            return;
        }

        try {
            boolean updated = scadaDomainService.processCommandResponse(
                acknowledgement.commandCode(),
                acknowledgement.equipmentCode(),
                success,
                acknowledgement.resultMessage());
            if (updated) {
                log.info("Processed command acknowledgement {} for {} with status {}",
                    acknowledgement.commandCode(), acknowledgement.equipmentCode(), acknowledgement.status());
            } else {
                log.debug("Ignored duplicate or unknown command acknowledgement {}", acknowledgement.commandCode());
            }
        } catch (SecurityException | CommandAcknowledgementConflictException e) {
            log.error("Rejected conflicting MQTT command acknowledgement from {}", topic, e);
        }
    }

    private String equipmentCodeFromTopic(String topic) {
        String prefix = topicPrefix.endsWith("/") ? topicPrefix : topicPrefix + "/";
        if (topic == null || !topic.startsWith(prefix) || !topic.endsWith(ACK_SUFFIX)) {
            throw new IllegalArgumentException("Invalid MQTT command acknowledgement topic");
        }
        String equipmentCode = topic.substring(prefix.length(), topic.length() - ACK_SUFFIX.length());
        if (equipmentCode.isBlank() || equipmentCode.contains("/")) {
            throw new IllegalArgumentException("Invalid equipment code in MQTT command acknowledgement topic");
        }
        return equipmentCode;
    }

    public record CommandAcknowledgement(
        int protocolVersion,
        String commandCode,
        String equipmentCode,
        String status,
        String resultMessage
    ) {
    }
}
