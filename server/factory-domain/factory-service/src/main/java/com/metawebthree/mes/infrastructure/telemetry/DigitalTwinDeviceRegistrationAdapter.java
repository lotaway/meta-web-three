package com.metawebthree.mes.infrastructure.telemetry;

import com.metawebthree.digitaltwin.domain.entity.Device;
import com.metawebthree.digitaltwin.domain.repository.DeviceRepository;
import com.metawebthree.digitaltwin.domain.port.DeviceStateSyncPort;
import com.metawebthree.mes.application.scada.port.DeviceRegistrationPort;
import com.metawebthree.mes.application.scada.exception.DeviceRegistrationException;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.dao.TransientDataAccessException;
import lombok.extern.slf4j.Slf4j;

@Slf4j
public class DigitalTwinDeviceRegistrationAdapter implements DeviceRegistrationPort {

    private static final int MAX_ATTEMPTS = 3;

    private final DeviceRepository deviceRepository;
    private final DeviceStateSyncPort deviceStateSyncPort;

    public DigitalTwinDeviceRegistrationAdapter(
            DeviceRepository deviceRepository, DeviceStateSyncPort deviceStateSyncPort) {
        this.deviceRepository = deviceRepository;
        this.deviceStateSyncPort = deviceStateSyncPort;
    }

    public DigitalTwinDeviceRegistrationAdapter(DeviceRepository deviceRepository) {
        this(deviceRepository, null);
    }

    private void syncDevice(Device device) {
        if (deviceStateSyncPort != null) deviceStateSyncPort.sync(device);
    }

    @Override
    public void ensureRegistered(String equipmentCode, String topic) {
        if (equipmentCode == null || equipmentCode.isBlank()) return;
        for (int attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
            try {
                registerIfMissing(equipmentCode, topic);
                return;
            } catch (TransientDataAccessException e) {
                if (attempt == MAX_ATTEMPTS) {
                    throw registrationFailure(equipmentCode, topic, e);
                }
                log.warn("Transient device registration failure for {} from {}; retrying attempt {}/{}",
                    equipmentCode, topic, attempt + 1, MAX_ATTEMPTS);
                pauseBeforeRetry(attempt, equipmentCode, topic);
            } catch (RuntimeException e) {
                throw registrationFailure(equipmentCode, topic, e);
            }
        }
    }

    private void registerIfMissing(String equipmentCode, String topic) {
        Device existing = deviceRepository.findByDeviceCode(equipmentCode).orElse(null);
        if (existing != null) {
            syncDevice(existing);
            return;
        }
        Device device = new Device();
        device.create(equipmentCode, equipmentCode, inferDeviceType(equipmentCode), null, null);
        device.setMqttTopic(topic);
        device.goOnline();
        try {
            deviceRepository.save(device);
            syncDevice(device);
            log.info("Auto-registered REAL device {} from telemetry topic {}", equipmentCode, topic);
        } catch (DuplicateKeyException e) {
            try {
                Device registered = deviceRepository.findByDeviceCode(equipmentCode).orElse(null);
                if (registered != null) {
                    syncDevice(registered);
                    return;
                }
            } catch (TransientDataAccessException lookupException) {
                e.addSuppressed(lookupException);
                throw lookupException;
            }
            throw e;
        }
    }

    private void pauseBeforeRetry(int attempt, String equipmentCode, String topic) {
        long delayMillis = 100L << (attempt - 1);
        try {
            Thread.sleep(delayMillis);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw registrationFailure(equipmentCode, topic, e);
        }
    }

    private DeviceRegistrationException registrationFailure(String equipmentCode, String topic, Throwable cause) {
        return new DeviceRegistrationException(
            "Failed to auto-register device " + equipmentCode + " from telemetry topic " + topic, cause);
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
