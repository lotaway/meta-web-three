package com.metawebthree.mes.application.scada;

import com.metawebthree.mes.domain.entity.AndonEvent;
import com.metawebthree.mes.domain.entity.Equipment;
import com.metawebthree.mes.domain.entity.WorkOrder;
import com.metawebthree.mes.domain.entity.scada.DeviceCommand;
import com.metawebthree.mes.domain.entity.scada.TelemetryMetric;
import com.metawebthree.mes.domain.entity.scada.TelemetryRecord;
import com.metawebthree.mes.domain.repository.AndonEventRepository;
import com.metawebthree.mes.domain.repository.EquipmentRepository;
import com.metawebthree.mes.domain.repository.WorkOrderRepository;
import com.metawebthree.mes.domain.repository.scada.DeviceCommandRepository;
import com.metawebthree.mes.domain.repository.scada.TelemetryRecordRepository;
import com.metawebthree.mes.domain.service.scada.CommandPublisher;
import com.metawebthree.mes.domain.service.scada.ScadaDomainService;
import com.metawebthree.mes.domain.service.scada.TelemetryStore;
import com.metawebthree.mes.application.scada.port.DeviceRegistrationPort;
import com.metawebthree.mes.application.scada.port.TelemetryPayloadParser;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;

import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Objects;
import java.util.UUID;
import java.util.stream.Collectors;

@Slf4j
@Service
public class ScadaDomainServiceImpl implements ScadaDomainService {

    private final TelemetryRecordRepository telemetryRecordRepository;
    private final DeviceCommandRepository deviceCommandRepository;
    private final EquipmentRepository equipmentRepository;
    private final AndonEventRepository andonEventRepository;
    private final WorkOrderRepository workOrderRepository;
    private final TelemetryPayloadParser payloadParser;
    private final Optional<TelemetryStore> telemetryStore;
    private final Optional<DeviceRegistrationPort> deviceRegistration;
    private final Optional<CommandPublisher> commandPublisher;

    private static final DateTimeFormatter FORMATTER = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss");

    public ScadaDomainServiceImpl(TelemetryRecordRepository telemetryRecordRepository,
                                   DeviceCommandRepository deviceCommandRepository,
                                   EquipmentRepository equipmentRepository,
                                   AndonEventRepository andonEventRepository,
                                   WorkOrderRepository workOrderRepository,
                                   TelemetryPayloadParser payloadParser,
                                   Optional<TelemetryStore> telemetryStore,
                                   Optional<DeviceRegistrationPort> deviceRegistration,
                                   Optional<CommandPublisher> commandPublisher) {
        this.telemetryRecordRepository = telemetryRecordRepository;
        this.deviceCommandRepository = deviceCommandRepository;
        this.equipmentRepository = equipmentRepository;
        this.andonEventRepository = andonEventRepository;
        this.workOrderRepository = workOrderRepository;
        this.payloadParser = payloadParser;
        this.telemetryStore = telemetryStore;
        this.deviceRegistration = deviceRegistration;
        this.commandPublisher = commandPublisher;
    }

    private void validateTelemetryIdentity(String equipmentCode, String topic) {
        if (equipmentCode == null || equipmentCode.isBlank()) {
            throw new IllegalArgumentException("Equipment code must not be blank");
        }
        if (topic == null || topic.isBlank()) {
            throw new IllegalArgumentException("Telemetry topic must not be blank");
        }
    }

    private void writeToInflux(TelemetryRecord record) {
        telemetryStore.ifPresent(store -> store.write(record));
    }

    private void ensureDeviceRegistered(String equipmentCode, String topic) {
        deviceRegistration.ifPresent(registration -> registration.ensureRegistered(equipmentCode, topic));
    }

    @Override
    public TelemetryRecord ingestTelemetry(String equipmentCode, String topic, String payload, LocalDateTime collectTime) {
        validateTelemetryIdentity(equipmentCode, topic);
        if (payload == null || payload.isBlank()) {
            throw new IllegalArgumentException("Telemetry payload must not be blank");
        }
        ensureDeviceRegistered(equipmentCode, topic);
        TelemetryRecord record = new TelemetryRecord();
        record.create(equipmentCode, topic, collectTime != null ? collectTime : LocalDateTime.now());

        Map<String, Object> data;
        try {
            data = payloadParser.parse(payload);
        } catch (IllegalArgumentException e) {
            throw new IllegalArgumentException("Invalid telemetry payload for " + equipmentCode, e);
        }
        if (data == null) {
            throw new IllegalArgumentException("Telemetry payload must be a JSON object");
        }
        for (Map.Entry<String, Object> entry : data.entrySet()) {
            TelemetryMetric metric = new TelemetryMetric();
            metric.setMetricCode(entry.getKey());
            metric.setMetricName(entry.getKey());
            if (entry.getValue() instanceof Number) {
                metric.setValue(((Number) entry.getValue()).doubleValue());
            }
            record.getMetrics().add(metric);
        }
        TelemetryRecord saved = telemetryRecordRepository.save(record);
        writeToInflux(saved);
        return saved;
    }

    @Override
    public TelemetryRecord ingestMetrics(String equipmentCode, String topic,
                                          List<TelemetryMetric> metrics, LocalDateTime collectTime,
                                          String eventId) {
        validateTelemetryIdentity(equipmentCode, topic);
        ensureDeviceRegistered(equipmentCode, topic);
        TelemetryRecord record = new TelemetryRecord();
        record.create(equipmentCode, topic, collectTime != null ? collectTime : LocalDateTime.now());
        record.setEventId(eventId);
        if (metrics != null) record.setMetrics(metrics);
        TelemetryRecord saved = telemetryRecordRepository.save(record);
        writeToInflux(saved);
        return saved;
    }

    @Override
    public DeviceCommand dispatchCommand(String equipmentCode, DeviceCommand.CommandType commandType,
                                          String payload, String createdBy) {
        String commandCode = "CMD-" + System.currentTimeMillis() + "-" + UUID.randomUUID().toString().substring(0, 8);
        DeviceCommand command = new DeviceCommand();
        command.create(commandCode, equipmentCode, commandType, payload, createdBy);
        DeviceCommand saved = deviceCommandRepository.save(command);
        publishCommand(saved);
        DeviceCommand current = deviceCommandRepository.findByCommandCode(commandCode).orElse(saved);
        log.info("Registered command {} for {} (status={}): {}", commandCode, equipmentCode, current.getStatus(), commandType);
        return current;
    }

    private void publishCommand(DeviceCommand command) {
        CommandPublisher publisher = commandPublisher.orElse(null);
        if (publisher == null || !publisher.enabled()) return;
        command.markPublishAttempted();
        deviceCommandRepository.update(command);
        try {
            if (publisher.publish(command)) {
                command.markSent();
            } else {
                command.markPublishFailed("MQTT publisher returned false");
                log.warn("Command {} publish returned false; status remains PENDING", command.getCommandCode());
            }
        } catch (RuntimeException e) {
            command.markPublishFailed(e.getClass().getSimpleName() + ": " + e.getMessage());
            log.warn("Failed to publish command {}; status remains PENDING", command.getCommandCode(), e);
        }
        deviceCommandRepository.updateIfPending(command);
    }

    @Override
    public boolean processCommandResponse(String commandCode, String equipmentCode, boolean success, String message) {
        DeviceCommand command = deviceCommandRepository.findByCommandCode(commandCode).orElse(null);
        if (command == null) return false;
        validateAcknowledgement(command, equipmentCode, commandCode);
        DeviceCommand.CommandStatus targetStatus = success
            ? DeviceCommand.CommandStatus.EXECUTED
            : DeviceCommand.CommandStatus.FAILED;
        if (isDuplicateOrInvalidAcknowledgement(command, targetStatus, message, commandCode)) return false;
        applyAcknowledgement(command, targetStatus, message);
        if (deviceCommandRepository.updateResponseIfAwaitingAcknowledgement(command)) return true;
        return reconcileConcurrentAcknowledgement(commandCode, targetStatus, message);
    }

    private void validateAcknowledgement(DeviceCommand command, String equipmentCode, String commandCode) {
        if (!Objects.equals(command.getEquipmentCode(), equipmentCode)) {
            throw new SecurityException("Command acknowledgement equipment does not match command " + commandCode);
        }
    }

    private boolean isDuplicateOrInvalidAcknowledgement(
        DeviceCommand command,
        DeviceCommand.CommandStatus targetStatus,
        String message,
        String commandCode
    ) {
        if (command.getStatus() == targetStatus) {
            if (Objects.equals(command.getResultMessage(), message)) return true;
            throw new CommandAcknowledgementConflictException("Conflicting duplicate acknowledgement for command " + commandCode);
        }
        if (command.getStatus() == DeviceCommand.CommandStatus.EXECUTED
            || command.getStatus() == DeviceCommand.CommandStatus.FAILED) {
            throw new CommandAcknowledgementConflictException("Command already has a different terminal result: " + commandCode);
        }
        if (!isAwaitingAcknowledgement(command.getStatus())) {
            throw new CommandAcknowledgementConflictException("Command cannot accept an acknowledgement from status "
                + command.getStatus() + ": " + commandCode);
        }
        return false;
    }

    private boolean isAwaitingAcknowledgement(DeviceCommand.CommandStatus status) {
        return status == DeviceCommand.CommandStatus.PENDING
            || status == DeviceCommand.CommandStatus.SENT
            || status == DeviceCommand.CommandStatus.DELIVERED
            || status == DeviceCommand.CommandStatus.TIMEOUT;
    }

    private void applyAcknowledgement(
        DeviceCommand command,
        DeviceCommand.CommandStatus targetStatus,
        String message
    ) {
        if (targetStatus == DeviceCommand.CommandStatus.EXECUTED) command.markExecuted(message);
        else command.markFailed(message);
    }

    private boolean reconcileConcurrentAcknowledgement(
        String commandCode,
        DeviceCommand.CommandStatus targetStatus,
        String message
    ) {
        DeviceCommand latest = deviceCommandRepository.findByCommandCode(commandCode).orElse(null);
        if (latest != null && latest.getStatus() == targetStatus
            && Objects.equals(latest.getResultMessage(), message)) return false;
        throw new CommandAcknowledgementConflictException("Conflicting concurrent acknowledgement for command " + commandCode);
    }

    @Override
    public List<TelemetryRecord> getLatestTelemetry(String equipmentCode, int limit) {
        List<TelemetryRecord> all = telemetryRecordRepository.findByEquipmentCode(equipmentCode);
        Collections.reverse(all);
        return all.stream().limit(limit).collect(Collectors.toList());
    }

    @Override
    public List<TelemetryRecord> getTelemetryByRange(String equipmentCode, LocalDateTime start, LocalDateTime end) {
        if (telemetryStore.isPresent()) return telemetryStore.get().queryRange(equipmentCode, start, end);
        return telemetryRecordRepository.findByEquipmentCodeAndTimeRange(equipmentCode, start, end);
    }

    @Override
    public TelemetryRecord getLatestTelemetryByMetric(String equipmentCode, String metricCode) {
        List<TelemetryRecord> records = telemetryRecordRepository.findByEquipmentCode(equipmentCode);
        return records.stream()
            .filter(r -> r.getMetrics() != null && r.getMetrics().stream()
                .anyMatch(m -> metricCode.equals(m.getMetricCode())))
            .reduce((first, second) -> second)
            .orElse(null);
    }

    @Override
    public DashboardMetrics getDashboardMetrics(String workshopId) {
        List<Equipment> equipments = findDashboardEquipments(workshopId);
        return new DashboardMetrics(
            equipments.size(),
            countEquipment(equipments, Equipment.EquipmentStatus.ONLINE),
            countEquipment(equipments, Equipment.EquipmentStatus.RUNNING),
            countEquipment(equipments, Equipment.EquipmentStatus.IDLE),
            countEquipment(equipments, Equipment.EquipmentStatus.WARNING),
            countEquipment(equipments, Equipment.EquipmentStatus.ERROR),
            countEquipment(equipments, Equipment.EquipmentStatus.OFFLINE),
            averageUtilization(equipments),
            sumTodayOutput(equipments),
            countPendingAlerts(workshopId),
            countPendingWorkOrders(workshopId)
        );
    }

    @Override
    public List<EquipmentStatusSummary> getEquipmentStatusSummary(String workshopId) {
        return findDashboardEquipments(workshopId).stream()
            .map(this::toEquipmentStatusSummary)
            .collect(Collectors.toList());
    }

    @Override
    public List<AlertSummary> getActiveAlerts(String workshopId) {
        List<AndonEvent> events = andonEventRepository.findByStatus(AndonEvent.AndonEventStatus.PENDING);
        if (workshopId != null && !workshopId.isEmpty()) {
            events = events.stream()
                .filter(event -> workshopId.equals(event.getWorkshopId()))
                .collect(Collectors.toList());
        }
        return events.stream().map(this::toAlertSummary).collect(Collectors.toList());
    }

    @Override
    public ProductionStats getProductionStats(String workshopId) {
        List<WorkOrder> orders = findProductionOrders(workshopId);
        int completedOutput = sumCompletedOutput(orders);
        int plannedOutput = sumPlannedOutput(orders);
        return new ProductionStats(
            orders.size(),
            countWorkOrders(orders, WorkOrder.WorkOrderStatus.IN_PROGRESS),
            countWorkOrders(orders, WorkOrder.WorkOrderStatus.COMPLETED),
            countWorkOrders(orders, WorkOrder.WorkOrderStatus.PENDING),
            completedOutput,
            plannedOutput,
            0,
            0,
            completionRate(completedOutput, plannedOutput)
        );
    }

    private List<Equipment> findDashboardEquipments(String workshopId) {
        return workshopId != null && !workshopId.isEmpty()
            ? equipmentRepository.findByWorkshopId(workshopId)
            : equipmentRepository.findAll();
    }

    private int countPendingAlerts(String workshopId) {
        if (workshopId == null || workshopId.isEmpty()) {
            return andonEventRepository.findByStatus(AndonEvent.AndonEventStatus.PENDING).size();
        }
        return (int) andonEventRepository.findByWorkshopId(workshopId).stream()
                .filter(event -> event.getStatus() == AndonEvent.AndonEventStatus.PENDING)
                .count();
    }

    private int countPendingWorkOrders(String workshopId) {
        if (workshopId == null || workshopId.isEmpty()) {
            return workOrderRepository.findByStatus(WorkOrder.WorkOrderStatus.PENDING).size();
        }
        return (int) workOrderRepository.findByWorkshopId(workshopId).stream()
                .filter(order -> order.getStatus() == WorkOrder.WorkOrderStatus.PENDING)
                .count();
    }

    private int countEquipment(List<Equipment> equipments, Equipment.EquipmentStatus status) {
        return (int) equipments.stream().filter(equipment -> equipment.getStatus() == status).count();
    }

    private double averageUtilization(List<Equipment> equipments) {
        double average = equipments.stream()
            .filter(equipment -> equipment.getUtilizationRate() != null)
            .mapToDouble(Equipment::getUtilizationRate)
            .average()
            .orElse(0.0);
        return Math.round(average * 100.0) / 100.0;
    }

    private int sumTodayOutput(List<Equipment> equipments) {
        return equipments.stream()
            .filter(equipment -> equipment.getTodayOutput() != null)
            .mapToInt(Equipment::getTodayOutput)
            .sum();
    }

    private EquipmentStatusSummary toEquipmentStatusSummary(Equipment equipment) {
        return new EquipmentStatusSummary(
            equipment.getId(),
            equipment.getEquipmentCode(),
            equipment.getEquipmentName(),
            equipment.getStatus() != null ? equipment.getStatus().name() : "UNKNOWN",
            equipment.getUtilizationRate(),
            equipment.getTodayOutput(),
            equipment.getLastHeartbeat() != null ? equipment.getLastHeartbeat().format(FORMATTER) : "-",
            equipment.getCurrentTaskNo()
        );
    }

    private AlertSummary toAlertSummary(AndonEvent event) {
        Equipment equipment = findEquipment(event.getEquipmentId()).orElse(null);
        String equipmentId = equipment != null ? String.valueOf(equipment.getId()) : event.getEquipmentId();
        String equipmentCode = equipment != null ? equipment.getEquipmentCode() : event.getEquipmentId();
        String equipmentName = equipment != null ? equipment.getEquipmentName() : null;
        return new AlertSummary(
            event.getId(),
            event.getEventNo(),
            event.getLevelCode(),
            event.getLevelName(),
            equipmentId,
            equipmentCode,
            equipmentName,
            event.getDescription(),
            event.getStatus() != null ? event.getStatus().name() : "UNKNOWN",
            event.getOccurredAt() != null ? event.getOccurredAt().format(FORMATTER) : "-",
            event.getReporterName()
        );
    }

    private Optional<Equipment> findEquipment(String equipmentReference) {
        if (equipmentReference == null || equipmentReference.isBlank()) {
            return Optional.empty();
        }
        Optional<Equipment> byCode = equipmentRepository.findByEquipmentCode(equipmentReference);
        if (byCode.isPresent()) {
            return byCode;
        }
        try {
            return equipmentRepository.findById(Long.parseLong(equipmentReference));
        } catch (NumberFormatException exception) {
            return Optional.empty();
        }
    }

    private List<WorkOrder> findProductionOrders(String workshopId) {
        return workshopId != null && !workshopId.isEmpty()
            ? workOrderRepository.findByWorkshopId(workshopId)
            : workOrderRepository.findAll();
    }

    private int countWorkOrders(List<WorkOrder> orders, WorkOrder.WorkOrderStatus status) {
        return (int) orders.stream().filter(order -> order.getStatus() == status).count();
    }

    private int sumCompletedOutput(List<WorkOrder> orders) {
        return orders.stream()
            .filter(order -> order.getCompletedQuantity() != null)
            .mapToInt(WorkOrder::getCompletedQuantity)
            .sum();
    }

    private int sumPlannedOutput(List<WorkOrder> orders) {
        return orders.stream()
            .filter(order -> order.getQuantity() != null)
            .mapToInt(WorkOrder::getQuantity)
            .sum();
    }

    private double completionRate(int completedOutput, int plannedOutput) {
        return plannedOutput > 0
            ? Math.round((double) completedOutput / plannedOutput * 10000.0) / 100.0
            : 0.0;
    }
}
