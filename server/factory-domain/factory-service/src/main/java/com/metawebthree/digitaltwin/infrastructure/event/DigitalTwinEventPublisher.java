package com.metawebthree.digitaltwin.infrastructure.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.digitaltwin.domain.entity.Alert;
import com.metawebthree.digitaltwin.domain.entity.Device;
import com.metawebthree.digitaltwin.domain.entity.ProductionLine;
import com.metawebthree.digitaltwin.domain.entity.Workshop;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.stereotype.Component;

import java.util.LinkedHashMap;
import java.util.Map;

@Slf4j
@Component
public class DigitalTwinEventPublisher {

    private final KafkaTemplate<String, String> kafkaTemplate;
    private final ObjectMapper objectMapper = new ObjectMapper();

    @Value("${digital-twin.kafka.topic-prefix:digital-twin}")
    private String topicPrefix = "digital-twin";

    public DigitalTwinEventPublisher(KafkaTemplate<String, String> kafkaTemplate) {
        this.kafkaTemplate = kafkaTemplate;
    }

    public void publishDeviceRegistered(Device device) {
        publishToKafka("device.registered", DigitalTwinEventType.DEVICE_REGISTERED, deviceFields(device));
    }

    public void publishDeviceStatusChanged(String deviceCode, String status) {
        Map<String, Object> fields = new LinkedHashMap<>();
        fields.put("deviceCode", deviceCode);
        fields.put("status", status);
        publishToKafka("device.status.changed", DigitalTwinEventType.DEVICE_STATUS_CHANGED, fields);
    }

    public void publishDevicePositionUpdated(String deviceCode, Double x, Double y, Double z, Double rotation) {
        Map<String, Object> fields = new LinkedHashMap<>();
        fields.put("deviceCode", deviceCode);
        fields.put("positionX", x);
        fields.put("positionY", y);
        fields.put("positionZ", z);
        fields.put("rotation", rotation);
        publishToKafka("device.position.updated", DigitalTwinEventType.DEVICE_POSITION_UPDATED, fields);
    }

    public void publishWorkshopCreated(Workshop workshop) {
        publishToKafka("workshop.created", DigitalTwinEventType.WORKSHOP_CREATED, workshopFields(workshop));
    }

    public void publishProductionLineCreated(ProductionLine line) {
        publishToKafka("production.line.created", DigitalTwinEventType.PRODUCTION_LINE_CREATED, productionLineFields(line));
    }

    public void publishProductionOutputUpdated(Map<String, Object> fields) {
        publishToKafka("production.output.updated", DigitalTwinEventType.PRODUCTION_OUTPUT_UPDATED, fields);
    }

    public void publishProductionOutputUpdated(ProductionLine line, Map<String, Object> stats) {
        Map<String, Object> fields = productionLineFields(line);
        fields.put("output", line.getCurrentOutput());
        fields.put("stats", stats);
        publishToKafka("production.output.updated", DigitalTwinEventType.PRODUCTION_OUTPUT_UPDATED, fields);
    }

    public void publishAlertCreated(Alert alert) {
        publishToKafka("alert.created", DigitalTwinEventType.ALERT_CREATED, alertFields(alert));
    }

    public void publishAlertAcknowledged(Alert alert) {
        publishToKafka("alert.acknowledged", DigitalTwinEventType.ALERT_ACKNOWLEDGED, alertFields(alert));
    }

    public void publishAlertResolved(Alert alert) {
        publishToKafka("alert.resolved", DigitalTwinEventType.ALERT_RESOLVED, alertFields(alert));
    }

    private Map<String, Object> deviceFields(Device device) {
        Map<String, Object> fields = new LinkedHashMap<>();
        fields.put("id", device.getId());
        fields.put("deviceCode", device.getDeviceCode());
        fields.put("deviceName", device.getDeviceName());
        fields.put("deviceType", device.getDeviceType());
        fields.put("workshopId", device.getWorkshopId());
        fields.put("productionLineId", device.getProductionLineId());
        fields.put("status", device.getStatus() != null ? device.getStatus().name() : null);
        fields.put("positionX", device.getPositionX());
        fields.put("positionY", device.getPositionY());
        fields.put("positionZ", device.getPositionZ());
        fields.put("rotation", device.getRotationY());
        fields.put("lastHeartbeat", DigitalTwinEventPayload.format(device.getLastHeartbeat()));
        fields.put("source", device.getSource() != null ? device.getSource().name() : null);
        fields.put("createdAt", DigitalTwinEventPayload.format(device.getCreatedAt()));
        fields.put("updatedAt", DigitalTwinEventPayload.format(device.getUpdatedAt()));
        return fields;
    }

    private Map<String, Object> workshopFields(Workshop workshop) {
        Map<String, Object> fields = new LinkedHashMap<>();
        fields.put("id", workshop.getId());
        fields.put("workshopCode", workshop.getWorkshopCode());
        fields.put("workshopName", workshop.getWorkshopName());
        fields.put("description", workshop.getDescription());
        fields.put("status", workshop.getStatus() != null ? workshop.getStatus().name() : null);
        fields.put("area", workshop.getArea());
        fields.put("location", workshop.getLocation());
        fields.put("centerX", workshop.getCenterX());
        fields.put("centerY", workshop.getCenterY());
        fields.put("width", workshop.getWidth());
        fields.put("length", workshop.getLength());
        fields.put("createdAt", DigitalTwinEventPayload.format(workshop.getCreatedAt()));
        fields.put("updatedAt", DigitalTwinEventPayload.format(workshop.getUpdatedAt()));
        return fields;
    }

    private Map<String, Object> productionLineFields(ProductionLine line) {
        Map<String, Object> fields = new LinkedHashMap<>();
        fields.put("id", line.getId());
        fields.put("lineCode", line.getLineCode());
        fields.put("lineName", line.getLineName());
        fields.put("workshopId", line.getWorkshopId());
        fields.put("status", line.getStatus() != null ? line.getStatus().name() : null);
        fields.put("capacity", line.getCapacity());
        fields.put("currentOutput", line.getCurrentOutput());
        fields.put("efficiency", line.getEfficiency());
        fields.put("productTypes", line.getProductTypes());
        fields.put("createdAt", DigitalTwinEventPayload.format(line.getCreatedAt()));
        fields.put("updatedAt", DigitalTwinEventPayload.format(line.getUpdatedAt()));
        return fields;
    }

    private Map<String, Object> alertFields(Alert alert) {
        Map<String, Object> fields = new LinkedHashMap<>();
        fields.put("id", alert.getId());
        fields.put("alertId", alert.getId());
        fields.put("alertCode", alert.getAlertCode());
        fields.put("deviceCode", alert.getDeviceCode());
        fields.put("workshopId", alert.getWorkshopId());
        fields.put("level", alert.getLevel() != null ? alert.getLevel().name() : null);
        fields.put("type", alert.getType() != null ? alert.getType().name() : null);
        fields.put("status", alert.getStatus() != null ? alert.getStatus().name() : null);
        fields.put("title", alert.getTitle());
        fields.put("description", alert.getDescription());
        fields.put("solution", alert.getSolution());
        fields.put("occurredAt", DigitalTwinEventPayload.format(alert.getOccurredAt()));
        fields.put("acknowledgedAt", DigitalTwinEventPayload.format(alert.getAcknowledgedAt()));
        fields.put("resolvedAt", DigitalTwinEventPayload.format(alert.getResolvedAt()));
        fields.put("acknowledgedBy", alert.getAcknowledgedBy());
        fields.put("resolvedBy", alert.getResolvedBy());
        fields.put("createdAt", DigitalTwinEventPayload.format(alert.getCreatedAt()));
        fields.put("updatedAt", DigitalTwinEventPayload.format(alert.getUpdatedAt()));
        return fields;
    }

    private void publishToKafka(String topic, DigitalTwinEventType eventType, Map<String, Object> fields) {
        try {
            Map<String, Object> payload = DigitalTwinEventPayload.of(eventType, fields);
            String message = objectMapper.writeValueAsString(payload);
            String topicName = topicPrefix + "." + topic;
            kafkaTemplate.send(topicName, message).whenComplete((result, ex) -> {
                if (ex != null) {
                    log.error("Failed to publish digital twin event to {}", topicName, ex);
                } else {
                    log.debug("Published digital twin event {} to {}", eventType, topicName);
                }
            });
        } catch (JsonProcessingException e) {
            log.error("Failed to serialize digital twin event for topic {}", topic, e);
        } catch (RuntimeException e) {
            log.error("Failed to send digital twin event to topic {}", topic, e);
        }
    }
}
