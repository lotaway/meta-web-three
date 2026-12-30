package com.metawebthree.digitaltwin.domain.service;

import com.metawebthree.digitaltwin.domain.entity.Device;
import com.metawebthree.digitaltwin.domain.repository.AlertRepository;
import com.metawebthree.digitaltwin.domain.repository.DeviceRepository;
import com.metawebthree.digitaltwin.domain.repository.ProductionLineRepository;
import com.metawebthree.digitaltwin.domain.repository.WorkshopRepository;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class DigitalTwinDomainServiceImplTest {

    private final DeviceRepository devices = mock(DeviceRepository.class);
    private final DigitalTwinDomainServiceImpl service = new DigitalTwinDomainServiceImpl(
            devices,
            mock(WorkshopRepository.class),
            mock(ProductionLineRepository.class),
            mock(AlertRepository.class));

    @Test
    void registerDevicePersistsRealSourceByDefault() {
        when(devices.save(any(Device.class))).thenAnswer(invocation -> invocation.getArgument(0));

        Device device = service.registerDevice("REAL-1", "Real device", "PLC", "WS-1", "LINE-1");

        assertEquals(Device.DeviceSource.REAL, device.getSource());
        verify(devices).save(device);
    }

    @Test
    void registerDevicePersistsDemoSourceBeforeReturning() {
        when(devices.save(any(Device.class))).thenAnswer(invocation -> invocation.getArgument(0));

        Device device = service.registerDevice(
                "DEMO-1", "Demo device", "AGV", "WS-1", "LINE-1", Device.DeviceSource.DEMO);

        assertEquals(Device.DeviceSource.DEMO, device.getSource());
        verify(devices).save(device);
    }
}
