package com.metawebthree.mes.application.scada;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.digitaltwin.domain.entity.Device;
import com.metawebthree.digitaltwin.domain.repository.DeviceRepository;
import com.metawebthree.mes.domain.entity.AndonEvent;
import com.metawebthree.mes.domain.entity.Equipment;
import com.metawebthree.mes.domain.entity.WorkOrder;
import com.metawebthree.mes.domain.entity.scada.DeviceCommand;
import com.metawebthree.mes.domain.repository.AndonEventRepository;
import com.metawebthree.mes.domain.repository.EquipmentRepository;
import com.metawebthree.mes.domain.repository.WorkOrderRepository;
import com.metawebthree.mes.domain.repository.scada.DeviceCommandRepository;
import com.metawebthree.mes.domain.repository.scada.TelemetryRecordRepository;
import com.metawebthree.mes.domain.service.scada.CommandPublisher;
import com.metawebthree.mes.domain.service.scada.TelemetryStore;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.beans.factory.ObjectProvider;

import java.util.List;
import java.util.Optional;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

@ExtendWith(MockitoExtension.class)
class ScadaDomainServiceImplTest {

    @Mock private TelemetryRecordRepository telemetryRecordRepository;
    @Mock private DeviceCommandRepository deviceCommandRepository;
    @Mock private EquipmentRepository equipmentRepository;
    @Mock private AndonEventRepository andonEventRepository;
    @Mock private WorkOrderRepository workOrderRepository;
    @Mock private DeviceRepository deviceRepository;
    @Mock private TelemetryStore telemetryStore;
    @Mock private CommandPublisher commandPublisher;

    private ScadaDomainServiceImpl service;

    @BeforeEach
    @SuppressWarnings("unchecked")
    void setUp() {
        ObjectProvider<TelemetryStore> storeProvider = org.mockito.Mockito.mock(ObjectProvider.class);
        ObjectProvider<DeviceRepository> deviceProvider = org.mockito.Mockito.mock(ObjectProvider.class);
        ObjectProvider<CommandPublisher> publisherProvider = org.mockito.Mockito.mock(ObjectProvider.class);
        // Each test exercises a different subset of these optional ports, so
        // stubs are lenient by design rather than mandatory in every test.
        org.mockito.Mockito.lenient().when(storeProvider.getIfAvailable()).thenReturn(null);
        org.mockito.Mockito.lenient().when(deviceProvider.getIfAvailable()).thenReturn(deviceRepository);
        org.mockito.Mockito.lenient().when(publisherProvider.getIfAvailable()).thenReturn(commandPublisher);

        service = new ScadaDomainServiceImpl(
            telemetryRecordRepository, deviceCommandRepository,
            equipmentRepository, andonEventRepository, workOrderRepository,
            new ObjectMapper(), storeProvider, deviceProvider, publisherProvider);
    }

    @Test
    void autoRegistersRealDeviceOnFirstTelemetry() {
        when(deviceRepository.findByDeviceCode("AGV-009")).thenReturn(Optional.empty());
        when(telemetryRecordRepository.save(any())).thenAnswer(inv -> inv.getArgument(0));

        service.ingestMetrics("AGV-009", "mes/equipment/AGV-009/telemetry", List.of(), null);

        ArgumentCaptor<Device> captor = ArgumentCaptor.forClass(Device.class);
        verify(deviceRepository).save(captor.capture());
        Device saved = captor.getValue();
        assertThat(saved.getDeviceCode()).isEqualTo("AGV-009");
        assertThat(saved.getDeviceType()).isEqualTo("AGV");
        assertThat(saved.getSource()).isEqualTo(Device.DeviceSource.REAL);
        assertThat(saved.getStatus()).isEqualTo(Device.DeviceStatus.ONLINE);
    }

    @Test
    void doesNotOverwriteExistingDemoDevice() {
        Device demo = new Device();
        demo.create("AGV-001", "demo", "AGV", null, null);
        demo.setSource(Device.DeviceSource.DEMO);
        when(deviceRepository.findByDeviceCode("AGV-001")).thenReturn(Optional.of(demo));
        when(telemetryRecordRepository.save(any())).thenAnswer(inv -> inv.getArgument(0));

        service.ingestMetrics("AGV-001", "mes/equipment/AGV-001/telemetry", List.of(), null);

        verify(deviceRepository, never()).save(any());
        assertThat(demo.getSource()).isEqualTo(Device.DeviceSource.DEMO);
    }

    @Test
    void commandStaysPendingWhenPublisherDisabled() {
        when(commandPublisher.enabled()).thenReturn(false);
        when(deviceCommandRepository.save(any())).thenAnswer(inv -> inv.getArgument(0));

        DeviceCommand result = service.dispatchCommand("AGV-001", DeviceCommand.CommandType.START, "{}", "tester");

        assertThat(result.getStatus()).isEqualTo(DeviceCommand.CommandStatus.PENDING);
        verify(commandPublisher, never()).publish(any(), any());
        verify(deviceCommandRepository, never()).update(any());
    }

    @Test
    void commandMarkedSentOnlyAfterSuccessfulPublish() {
        when(commandPublisher.enabled()).thenReturn(true);
        when(commandPublisher.publish("AGV-001", "{}")).thenReturn(true);
        when(deviceCommandRepository.save(any())).thenAnswer(inv -> inv.getArgument(0));

        DeviceCommand result = service.dispatchCommand("AGV-001", DeviceCommand.CommandType.START, "{}", "tester");

        assertThat(result.getStatus()).isEqualTo(DeviceCommand.CommandStatus.SENT);
        verify(commandPublisher).publish("AGV-001", "{}");
        verify(deviceCommandRepository).update(result);
    }

    @Test
    void failedPublishKeepsCommandPending() {
        when(commandPublisher.enabled()).thenReturn(true);
        when(commandPublisher.publish("AGV-001", "{}")).thenReturn(false);
        when(deviceCommandRepository.save(any())).thenAnswer(inv -> inv.getArgument(0));

        DeviceCommand result = service.dispatchCommand("AGV-001", DeviceCommand.CommandType.START, "{}", "tester");

        assertThat(result.getStatus()).isEqualTo(DeviceCommand.CommandStatus.PENDING);
        verify(deviceCommandRepository, never()).update(any());
    }
}
