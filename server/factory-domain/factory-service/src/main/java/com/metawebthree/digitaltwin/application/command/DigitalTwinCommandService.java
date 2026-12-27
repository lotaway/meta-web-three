package com.metawebthree.digitaltwin.application.command;

import com.metawebthree.digitaltwin.application.query.DigitalTwinQueryService;
import com.metawebthree.digitaltwin.domain.entity.Alert;
import com.metawebthree.digitaltwin.domain.entity.Device;
import com.metawebthree.digitaltwin.domain.service.DigitalTwinDomainService;
import com.metawebthree.digitaltwin.infrastructure.event.DigitalTwinEventPublisher;
import org.springframework.stereotype.Service;

import java.util.Map;

@Service
public class DigitalTwinCommandService {

    private final DigitalTwinDomainService domainService;
    private final DigitalTwinQueryService queryService;
    private final DigitalTwinEventPublisher eventPublisher;

    public DigitalTwinCommandService(
            DigitalTwinDomainService domainService,
            DigitalTwinQueryService queryService,
            DigitalTwinEventPublisher eventPublisher) {
        this.domainService = domainService;
        this.queryService = queryService;
        this.eventPublisher = eventPublisher;
    }

    public Long registerDevice(String deviceCode, String deviceName, String deviceType,
                               String workshopId, String productionLineId) {
        Device device = domainService.registerDevice(
            deviceCode, deviceName, deviceType, workshopId, productionLineId);
        eventPublisher.publishDeviceRegistered(device);
        return device.getId();
    }

    public void updateDeviceStatus(String deviceCode, Device.DeviceStatus status) {
        domainService.updateDeviceStatus(deviceCode, status);
        eventPublisher.publishDeviceStatusChanged(deviceCode, status.name());
    }

    public void deviceHeartbeat(String deviceCode) {
        domainService.deviceHeartbeat(deviceCode);
    }

    public void updateDevicePosition(String deviceCode, Double x, Double y, Double z, Double rotation) {
        domainService.updateDevicePosition(deviceCode, x, y, z, rotation);
        eventPublisher.publishDevicePositionUpdated(deviceCode, x, y, z, rotation);
    }

    public Long createWorkshop(String workshopCode, String workshopName, String description) {
        var workshop = domainService.createWorkshop(workshopCode, workshopName, description);
        eventPublisher.publishWorkshopCreated(workshop);
        return workshop.getId();
    }

    public Long createProductionLine(String lineCode, String lineName,
                                     String workshopId, Integer capacity) {
        var line = domainService.createProductionLine(lineCode, lineName, workshopId, capacity);
        eventPublisher.publishProductionLineCreated(line);
        return line.getId();
    }

    public void updateProductionLineOutput(String lineCode, Integer output) {
        domainService.updateProductionLineOutput(lineCode, output);
        Map<String, Object> stats = Map.of(
            "onlineDeviceCount", queryService.getOnlineDeviceCount(),
            "activeAlertCount", queryService.getActiveAlertCount(),
            "averageEfficiency", queryService.getAverageEfficiency()
        );
        eventPublisher.publishProductionOutputUpdated(Map.of(
            "lineCode", lineCode,
            "output", output,
            "stats", stats
        ));
    }

    public Long createAlert(String deviceCode, String workshopId, Alert.AlertLevel level,
                            Alert.AlertType type, String title, String description) {
        Alert alert = domainService.createAlert(deviceCode, workshopId, level, type, title, description);
        eventPublisher.publishAlertCreated(alert);
        return alert.getId();
    }

    public void acknowledgeAlert(Long alertId, String acknowledgedBy) {
        Alert alert = domainService.acknowledgeAlert(alertId, acknowledgedBy);
        eventPublisher.publishAlertAcknowledged(alert);
    }

    public void resolveAlert(Long alertId, String solution, String resolvedBy) {
        Alert alert = domainService.resolveAlert(alertId, solution, resolvedBy);
        eventPublisher.publishAlertResolved(alert);
    }
}
