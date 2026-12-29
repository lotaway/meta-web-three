package com.metawebthree.mes.infrastructure.telemetry;

import com.metawebthree.digitaltwin.domain.entity.Device;
import com.metawebthree.digitaltwin.domain.repository.DeviceRepository;
import com.metawebthree.digitaltwin.domain.port.DeviceStateSyncPort;
import com.metawebthree.mes.domain.entity.Equipment;
import com.metawebthree.mes.domain.repository.EquipmentRepository;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;

import java.util.List;

@Component
@Transactional
public class DigitalTwinEquipmentSyncAdapter implements DeviceStateSyncPort {

    private final EquipmentRepository equipmentRepository;
    private final DeviceRepository deviceRepository;

    public DigitalTwinEquipmentSyncAdapter(
            EquipmentRepository equipmentRepository, DeviceRepository deviceRepository) {
        this.equipmentRepository = equipmentRepository;
        this.deviceRepository = deviceRepository;
    }

    @Override
    public void syncByCode(String deviceCode) {
        if (deviceCode == null || deviceCode.isBlank()) return;
        deviceRepository.findByDeviceCode(deviceCode).ifPresent(this::sync);
    }

    @Override
    public void sync(Device device) {
        if (device == null || device.getDeviceCode() == null || device.getDeviceCode().isBlank()) return;
        List<Equipment> matches = equipmentRepository.findByDigitalTwinDeviceCode(device.getDeviceCode());
        if (matches.size() > 1) {
            throw new IllegalStateException("Digital twin device is bound to multiple equipment records: " + device.getDeviceCode());
        }
        if (matches.isEmpty()) return;
        Equipment equipment = matches.get(0);
        equipment.syncFromDigitalTwin(
                device.getStatus() == null ? null : device.getStatus().name(),
                device.getLastHeartbeat());
        if (device.getPositionX() != null || device.getPositionY() != null
                || device.getPositionZ() != null || device.getRotationY() != null) {
            equipment.updatePosition(
                    device.getPositionX(), device.getPositionY(), device.getPositionZ(), device.getRotationY());
        }
        equipmentRepository.update(equipment);
    }
}
