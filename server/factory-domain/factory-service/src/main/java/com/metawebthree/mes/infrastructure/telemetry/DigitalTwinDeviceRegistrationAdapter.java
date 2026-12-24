package com.metawebthree.mes.infrastructure.telemetry;

import com.metawebthree.digitaltwin.domain.entity.Device;
import com.metawebthree.digitaltwin.domain.repository.DeviceRepository;
import com.metawebthree.mes.application.scada.port.DeviceRegistrationPort;
import com.metawebthree.mes.application.scada.exception.DeviceRegistrationException;
import org.springframework.dao.DuplicateKeyException;
import lombok.extern.slf4j.Slf4j;

@Slf4j
public class DigitalTwinDeviceRegistrationAdapter implements DeviceRegistrationPort {

    private final DeviceRepository deviceRepository;

    public DigitalTwinDeviceRegistrationAdapter(DeviceRepository deviceRepository) {
        this.deviceRepository = deviceRepository;
    }

    @Override
    public void ensureRegistered(String equipmentCode, String topic) {
        if (equipmentCode == null || equipmentCode.isBlank()) return;
        try {
            if (deviceRepository.findByDeviceCode(equipmentCode).isPresent()) return;
            Device device = new Device();
            device.create(equipmentCode, equipmentCode, inferDeviceType(equipmentCode), null, null);
            device.setMqttTopic(topic);
            device.goOnline();
            deviceRepository.save(device);
            log.info("Auto-registered REAL device {} from telemetry topic {}", equipmentCode, topic);
        } catch (DuplicateKeyException e) {
            try {
                if (deviceRepository.findByDeviceCode(equipmentCode).isPresent()) return;
            } catch (RuntimeException lookupException) {
                e.addSuppressed(lookupException);
            }
            throw new DeviceRegistrationException(
                    "Failed to confirm concurrent registration of device " + equipmentCode
                            + " from telemetry topic " + topic, e);
        } catch (RuntimeException e) {
            throw new DeviceRegistrationException(
                    "Failed to auto-register device " + equipmentCode + " from telemetry topic " + topic, e);
        }
    }

    private static String inferDeviceType(String equipmentCode) {
        String code = equipmentCode.toUpperCase();
        if (code.startsWith("AGV")) return "AGV";
        if (code.startsWith("ROBOT")) return "ROBOT";
        if (code.startsWith("PLC")) return "PLC";
        if (code.startsWith("CONVEYOR")) return "CONVEYOR";
        return "GENERIC";
    }
}
