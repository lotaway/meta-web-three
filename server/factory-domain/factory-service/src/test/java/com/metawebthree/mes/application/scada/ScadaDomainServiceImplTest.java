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
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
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
        verify(commandPublisher, never()).publish(any());
        verify(deviceCommandRepository, never()).update(any());
    }

    @Test
    void commandMarkedSentOnlyAfterSuccessfulPublish() {
        when(commandPublisher.enabled()).thenReturn(true);
        when(commandPublisher.publish(any())).thenReturn(true);
        when(deviceCommandRepository.save(any())).thenAnswer(inv -> inv.getArgument(0));

        DeviceCommand result = service.dispatchCommand("AGV-001", DeviceCommand.CommandType.START, "{}", "tester");

        assertThat(result.getStatus()).isEqualTo(DeviceCommand.CommandStatus.SENT);
        verify(commandPublisher).publish(any());
        verify(deviceCommandRepository).update(result);
        verify(deviceCommandRepository).updateIfPending(result);
    }

    @Test
    void failedPublishKeepsCommandPending() {
        when(commandPublisher.enabled()).thenReturn(true);
        when(commandPublisher.publish(any())).thenReturn(false);
        when(deviceCommandRepository.save(any())).thenAnswer(inv -> inv.getArgument(0));

        DeviceCommand result = service.dispatchCommand("AGV-001", DeviceCommand.CommandType.START, "{}", "tester");

        assertThat(result.getStatus()).isEqualTo(DeviceCommand.CommandStatus.PENDING);
        assertThat(result.getPublishAttempts()).isEqualTo(1);
        assertThat(result.getLastPublishError()).isNotBlank();
        verify(deviceCommandRepository).update(result);
        verify(deviceCommandRepository).updateIfPending(result);
    }

    @Test
    void fastDeviceAcknowledgementIsNotOverwrittenByPublishCompletion() {
        when(commandPublisher.enabled()).thenReturn(true);
        when(commandPublisher.publish(any())).thenReturn(true);
        when(deviceCommandRepository.save(any())).thenAnswer(inv -> inv.getArgument(0));
        DeviceCommand acknowledged = new DeviceCommand();
        acknowledged.create("CMD-FAST-ACK", "AGV-001", DeviceCommand.CommandType.START, "{}", "tester");
        acknowledged.setId(1L);
        acknowledged.markExecuted("done");
        when(deviceCommandRepository.findByCommandCode(anyString())).thenReturn(Optional.of(acknowledged));

        DeviceCommand result = service.dispatchCommand("AGV-001", DeviceCommand.CommandType.START, "{}", "tester");

        assertThat(result.getStatus()).isEqualTo(DeviceCommand.CommandStatus.EXECUTED);
        verify(deviceCommandRepository).updateIfPending(any());
    }

    @Test
    void duplicateCommandAcknowledgementDoesNotUpdateTerminalStateAgain() {
        DeviceCommand command = new DeviceCommand();
        command.create("CMD-DUPLICATE", "AGV-001", DeviceCommand.CommandType.START, "{}", "tester");
        command.setId(1L);
        command.markExecuted("done");
        when(deviceCommandRepository.findByCommandCode("CMD-DUPLICATE")).thenReturn(Optional.of(command));

        boolean updated = service.processCommandResponse("CMD-DUPLICATE", "AGV-001", true, "done");

        assertThat(updated).isFalse();
        verify(deviceCommandRepository, never()).updateResponseIfAwaitingAcknowledgement(any());
    }

    @Test
    void commandAcknowledgementMustMatchEquipmentIdentity() {
        DeviceCommand command = new DeviceCommand();
        command.create("CMD-EQUIPMENT", "AGV-001", DeviceCommand.CommandType.START, "{}", "tester");
        command.setId(1L);
        when(deviceCommandRepository.findByCommandCode("CMD-EQUIPMENT")).thenReturn(Optional.of(command));

        assertThatThrownBy(() -> service.processCommandResponse(
            "CMD-EQUIPMENT", "AGV-002", true, "done"))
            .isInstanceOf(SecurityException.class);
    }

    @Test
    void commandAcknowledgementUpdatesPendingCommand() {
        DeviceCommand command = new DeviceCommand();
        command.create("CMD-PENDING", "AGV-001", DeviceCommand.CommandType.START, "{}", "tester");
        command.setId(1L);
        when(deviceCommandRepository.findByCommandCode("CMD-PENDING")).thenReturn(Optional.of(command));
        when(deviceCommandRepository.updateResponseIfAwaitingAcknowledgement(any())).thenReturn(true);

        boolean updated = service.processCommandResponse("CMD-PENDING", "AGV-001", true, "done");

        assertThat(updated).isTrue();
        assertThat(command.getStatus()).isEqualTo(DeviceCommand.CommandStatus.EXECUTED);
        verify(deviceCommandRepository).updateResponseIfAwaitingAcknowledgement(command);
    }
}
