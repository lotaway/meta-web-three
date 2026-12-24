package com.metawebthree.mes.application.scada;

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
import com.metawebthree.mes.application.scada.port.DeviceRegistrationPort;
import com.metawebthree.mes.application.scada.port.TelemetryPayloadParser;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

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
    @Mock private DeviceRegistrationPort deviceRegistration;
    @Mock private TelemetryPayloadParser payloadParser;
    @Mock private CommandPublisher commandPublisher;

    private ScadaDomainServiceImpl service;

    @BeforeEach
    void setUp() {
        service = new ScadaDomainServiceImpl(
            telemetryRecordRepository, deviceCommandRepository,
            equipmentRepository, andonEventRepository, workOrderRepository,
            payloadParser, Optional.empty(), Optional.of(deviceRegistration), Optional.of(commandPublisher));
    }

    @Test
    void delegatesDeviceRegistrationForFirstTelemetry() {
        when(telemetryRecordRepository.save(any())).thenAnswer(inv -> inv.getArgument(0));

        service.ingestMetrics("AGV-009", "mes/equipment/AGV-009/telemetry", List.of(), null);

        verify(deviceRegistration).ensureRegistered("AGV-009", "mes/equipment/AGV-009/telemetry");
    }

    @Test
    void delegatesExistingDeviceHandlingToRegistrationPort() {
        when(telemetryRecordRepository.save(any())).thenAnswer(inv -> inv.getArgument(0));

        service.ingestMetrics("AGV-001", "mes/equipment/AGV-001/telemetry", List.of(), null);

        verify(deviceRegistration).ensureRegistered("AGV-001", "mes/equipment/AGV-001/telemetry");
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
