package com.metawebthree.mes.infrastructure.telemetry;

import com.metawebthree.digitaltwin.domain.entity.Device;
import com.metawebthree.digitaltwin.domain.port.DeviceStateSyncPort;
import com.metawebthree.mes.domain.entity.Equipment;
import com.metawebthree.mes.domain.repository.EquipmentRepository;
import org.springframework.stereotype.Component;

import java.util.List;

@Component
public class DigitalTwinEquipmentSyncAdapter implements DeviceStateSyncPort {

    private final EquipmentRepository equipmentRepository;

    public DigitalTwinEquipmentSyncAdapter(EquipmentRepository equipmentRepository) {
        this.equipmentRepository = equipmentRepository;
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
