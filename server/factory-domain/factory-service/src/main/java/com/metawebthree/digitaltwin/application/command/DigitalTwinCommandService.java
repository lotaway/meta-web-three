package com.metawebthree.digitaltwin.application.command;

import com.metawebthree.digitaltwin.application.query.DigitalTwinQueryService;
import com.metawebthree.digitaltwin.domain.entity.Device;
import com.metawebthree.digitaltwin.domain.entity.Alert;
import com.metawebthree.digitaltwin.domain.service.DigitalTwinDomainService;
import com.metawebthree.digitaltwin.infrastructure.event.DigitalTwinEventPayload;
import com.metawebthree.digitaltwin.infrastructure.event.DigitalTwinEventPublisher;
import com.metawebthree.digitaltwin.infrastructure.event.DigitalTwinEventType;
import com.metawebthree.digitaltwin.interfaces.websocket.DigitalTwinWebSocketHandler;
import org.springframework.stereotype.Service;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;

@Service
public class DigitalTwinCommandService {

    private final DigitalTwinDomainService domainService;
    private final DigitalTwinQueryService queryService;
    private final DigitalTwinEventPublisher eventPublisher;
    private final DigitalTwinWebSocketHandler webSocketHandler;

    public DigitalTwinCommandService(
            DigitalTwinDomainService domainService,
            DigitalTwinQueryService queryService,
            DigitalTwinEventPublisher eventPublisher,
            DigitalTwinWebSocketHandler webSocketHandler) {
        this.domainService = domainService;
        this.queryService = queryService;
        this.eventPublisher = eventPublisher;
        this.webSocketHandler = webSocketHandler;
    }

    private void broadcast(DigitalTwinEventType type, Map<String, Object> fields) {
        webSocketHandler.broadcast(Map.of("type", type.name(), "data", DigitalTwinEventPayload.of(type, fields)));
    }

    public Long registerDevice(String deviceCode, String deviceName, String deviceType,
                               String workshopId, String productionLineId) {
        Device device = domainService.registerDevice(
            deviceCode, deviceName, deviceType, workshopId, productionLineId);
        Map<String, Object> fields = deviceFields(device);
        eventPublisher.publishDeviceRegistered(fields);
        broadcast(DigitalTwinEventType.DEVICE_REGISTERED, fields);
        return device.getId();
    }

    public void updateDeviceStatus(String deviceCode, Device.DeviceStatus status) {
        domainService.updateDeviceStatus(deviceCode, status);
        Map<String, Object> fields = new HashMap<>();
        fields.put("deviceCode", deviceCode);
        fields.put("status", status.name());
        fields = withStats(fields);
        eventPublisher.publishDeviceStatusChanged(fields);
        broadcast(DigitalTwinEventType.DEVICE_STATUS_CHANGED, fields);
    }

    public void deviceHeartbeat(String deviceCode) {
        domainService.deviceHeartbeat(deviceCode);
    }

    public void updateDevicePosition(String deviceCode, Double x, Double y, Double z, Double rotation) {
        domainService.updateDevicePosition(deviceCode, x, y, z, rotation);
        eventPublisher.publishDevicePositionUpdated(deviceCode, x, y, z, rotation);
        Map<String, Object> position = new HashMap<>();
        position.put("x", x);
        position.put("y", y);
        position.put("z", z);
        Map<String, Object> fields = new HashMap<>();
        fields.put("deviceCode", deviceCode);
        fields.put("position", position);
        fields.put("rotation", rotation);
        broadcast(DigitalTwinEventType.DEVICE_POSITION_UPDATED, fields);
    }

    public Long createWorkshop(String workshopCode, String workshopName, String description) {
        var workshop = domainService.createWorkshop(workshopCode, workshopName, description);
        Map<String, Object> fields = workshopFields(workshop);
        eventPublisher.publishWorkshopCreated(fields);
        broadcast(DigitalTwinEventType.WORKSHOP_CREATED, fields);
        return workshop.getId();
    }

    public Long createProductionLine(String lineCode, String lineName,
                                     String workshopId, Integer capacity) {
        var line = domainService.createProductionLine(lineCode, lineName, workshopId, capacity);
        Map<String, Object> fields = productionLineFields(line);
        eventPublisher.publishProductionLineCreated(fields);
        broadcast(DigitalTwinEventType.PRODUCTION_LINE_CREATED, fields);
        return line.getId();
    }

    public void updateProductionLineOutput(String lineCode, Integer output) {
        domainService.updateProductionLineOutput(lineCode, output);
        Map<String, Object> stats = Map.of(
            "onlineDeviceCount", queryService.getOnlineDeviceCount(),
            "activeAlertCount", queryService.getActiveAlertCount(),
            "averageEfficiency", queryService.getAverageEfficiency()
        );
        Map<String, Object> fields = Map.of(
            "lineCode", lineCode,
            "output", output,
            "stats", stats
        );
        eventPublisher.publishProductionOutputUpdated(fields);
        broadcast(DigitalTwinEventType.PRODUCTION_OUTPUT_UPDATED, fields);
    }

    public Long createAlert(String deviceCode, String workshopId, Alert.AlertLevel level,
                            Alert.AlertType type, String title, String description) {
        Alert alert = domainService.createAlert(deviceCode, workshopId, level, type, title, description);
        Map<String, Object> fields = withStats(alertFields(alert));
        eventPublisher.publishAlertCreated(fields);
        broadcast(DigitalTwinEventType.ALERT_CREATED, fields);
        return alert.getId();
    }

    private Map<String, Object> withStats(Map<String, Object> fields) {
        Map<String, Object> eventFields = new HashMap<>(fields);
        Map<String, Object> stats = new HashMap<>();
        stats.put("onlineDeviceCount", queryService.getOnlineDeviceCount());
        stats.put("activeAlertCount", queryService.getActiveAlertCount());
        stats.put("averageEfficiency", queryService.getAverageEfficiency());
        eventFields.put("stats", stats);
        return eventFields;
    }

    private Map<String, Object> deviceFields(Device device) {
        Map<String, Object> fields = new HashMap<>();
        fields.put("id", device.getId());
        fields.put("deviceCode", device.getDeviceCode());
        fields.put("deviceName", device.getDeviceName());
        fields.put("deviceType", device.getDeviceType());
        fields.put("workshopId", Objects.requireNonNullElse(device.getWorkshopId(), ""));
        fields.put("productionLineId", Objects.requireNonNullElse(device.getProductionLineId(), ""));
        fields.put("status", device.getStatus().name());
        fields.put("positionX", Objects.requireNonNullElse(device.getPositionX(), 0D));
        fields.put("positionY", Objects.requireNonNullElse(device.getPositionY(), 0D));
        fields.put("positionZ", Objects.requireNonNullElse(device.getPositionZ(), 0D));
        fields.put("rotation", Objects.requireNonNullElse(device.getRotationY(), 0D));
        fields.put("efficiency", 0D);
        fields.put("lastHeartbeat", Objects.requireNonNullElse(DigitalTwinEventPayload.format(device.getLastHeartbeat()), ""));
        fields.put("source", device.getSource().name());
        fields.put("createdAt", DigitalTwinEventPayload.format(device.getCreatedAt()));
        fields.put("updatedAt", DigitalTwinEventPayload.format(device.getUpdatedAt()));
        return fields;
    }

    private Map<String, Object> workshopFields(Workshop workshop) {
        Map<String, Object> fields = new HashMap<>();
        fields.put("id", workshop.getId());
        fields.put("workshopCode", workshop.getWorkshopCode());
        fields.put("workshopName", workshop.getWorkshopName());
        fields.put("description", Objects.requireNonNullElse(workshop.getDescription(), ""));
        fields.put("createdAt", DigitalTwinEventPayload.format(workshop.getCreatedAt()));
        return fields;
    }

    private Map<String, Object> productionLineFields(ProductionLine line) {
        Map<String, Object> fields = new HashMap<>();
        fields.put("id", line.getId());
        fields.put("lineCode", line.getLineCode());
        fields.put("lineName", line.getLineName());
        fields.put("workshopId", line.getWorkshopId());
        fields.put("capacity", Objects.requireNonNullElse(line.getCapacity(), 0));
        fields.put("createdAt", DigitalTwinEventPayload.format(line.getCreatedAt()));
        return fields;
    }

    private Map<String, Object> alertFields(Alert alert) {
        Map<String, Object> fields = new HashMap<>();
        fields.put("id", alert.getId());
        fields.put("alertId", alert.getId());
        fields.put("alertCode", alert.getAlertCode());
        fields.put("deviceCode", alert.getDeviceCode());
        fields.put("workshopId", alert.getWorkshopId());
        fields.put("level", alert.getLevel().name());
        fields.put("type", alert.getType().name());
        fields.put("title", alert.getTitle());
        fields.put("description", alert.getDescription());
        fields.put("status", alert.getStatus().name());
        fields.put("solution", alert.getSolution());
        fields.put("acknowledgedBy", alert.getAcknowledgedBy());
        fields.put("resolvedBy", alert.getResolvedBy());
        fields.put("occurredAt", DigitalTwinEventPayload.format(alert.getOccurredAt()));
        fields.put("acknowledgedAt", DigitalTwinEventPayload.format(alert.getAcknowledgedAt()));
        fields.put("resolvedAt", DigitalTwinEventPayload.format(alert.getResolvedAt()));
        fields.put("createdAt", DigitalTwinEventPayload.format(alert.getCreatedAt()));
        return fields;
    }

    public void acknowledgeAlert(Long alertId, String acknowledgedBy) {
        domainService.acknowledgeAlert(alertId, acknowledgedBy);
        Alert alert = queryService.getAlertById(alertId)
            .orElseThrow(() -> new IllegalStateException("Alert not found: " + alertId));
        Map<String, Object> fields = alertFields(alert);
        eventPublisher.publishAlertAcknowledged(fields);
        broadcast(DigitalTwinEventType.ALERT_ACKNOWLEDGED, fields);
    }

    public void resolveAlert(Long alertId, String solution, String resolvedBy) {
        domainService.resolveAlert(alertId, solution, resolvedBy);
        Alert alert = queryService.getAlertById(alertId)
            .orElseThrow(() -> new IllegalStateException("Alert not found: " + alertId));
        Map<String, Object> fields = alertFields(alert);
        eventPublisher.publishAlertResolved(fields);
        broadcast(DigitalTwinEventType.ALERT_RESOLVED, fields);
    }
}
