package com.metawebthree.mes.application.command;

import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.mes.domain.model.OutboxEventDO;
import com.metawebthree.mes.domain.service.MesDomainService;
import com.metawebthree.mes.infrastructure.event.MesEventPublisher;
import com.metawebthree.mes.infrastructure.persistence.mapper.OutboxEventMapper;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.LocalDateTime;
import java.util.UUID;

@Slf4j
@Service
public class MesCommandService {

    private final MesDomainService domainService;
    private final MesEventPublisher eventPayloadFactory;
    private final OutboxEventMapper outboxEventMapper;

    public MesCommandService(MesDomainService domainService,
                             MesEventPublisher eventPayloadFactory,
                             OutboxEventMapper outboxEventMapper) {
        this.domainService = domainService;
        this.eventPayloadFactory = eventPayloadFactory;
        this.outboxEventMapper = outboxEventMapper;
    }

    @Transactional
    public Long createWorkOrder(String workOrderNo, String productCode, String productName,
                                Integer quantity, String workshopId, String processRouteId) {
        var workOrder = domainService.createWorkOrder(
            workOrderNo, productCode, productName, quantity, workshopId, processRouteId);
        String eventId = UUID.randomUUID().toString();
        saveOutboxEvent(
            "WORK_ORDER",
            workOrder.getId(),
            "WORK_ORDER_CREATED",
            "work.order.created",
            workOrderNo,
            eventId,
            eventPayloadFactory.serializeWorkOrderCreated(workOrder.getId(), workOrderNo, eventId)
        );
        return workOrder.getId();
    }

    @Transactional
    public void releaseWorkOrder(Long workOrderId) {
        domainService.releaseWorkOrder(workOrderId);
        String eventId = UUID.randomUUID().toString();
        saveOutboxEvent(
            "WORK_ORDER",
            workOrderId,
            "WORK_ORDER_RELEASED",
            "work.order.released",
            String.valueOf(workOrderId),
            eventId,
            eventPayloadFactory.serializeWorkOrderReleased(workOrderId, eventId)
        );
    }

    @Transactional
    public void startWorkOrder(Long workOrderId) {
        domainService.startWorkOrder(workOrderId);
        String eventId = UUID.randomUUID().toString();
        saveOutboxEvent(
            "WORK_ORDER",
            workOrderId,
            "WORK_ORDER_STARTED",
            "work.order.started",
            String.valueOf(workOrderId),
            eventId,
            eventPayloadFactory.serializeWorkOrderStarted(workOrderId, eventId)
        );
    }

    @Transactional
    public void completeWorkOrder(Long workOrderId) {
        domainService.completeWorkOrder(workOrderId);
        String eventId = UUID.randomUUID().toString();
        saveOutboxEvent(
            "WORK_ORDER",
            workOrderId,
            "WORK_ORDER_COMPLETED",
            "work.order.completed",
            String.valueOf(workOrderId),
            eventId,
            eventPayloadFactory.serializeWorkOrderCompleted(workOrderId, eventId)
        );
    }

    @Transactional
    public void createTask(String taskNo, Long workOrderId, String workstationId,
                           String processCode, Integer quantity, String operatorId) {
        var task = domainService.createTask(
            taskNo, workOrderId, workstationId, processCode, quantity, operatorId);
        String eventId = UUID.randomUUID().toString();
        saveOutboxEvent(
            "TASK",
            task.getId(),
            "TASK_CREATED",
            "task.created",
            taskNo,
            eventId,
            eventPayloadFactory.serializeTaskCreated(task.getId(), taskNo, eventId)
        );
    }

    @Transactional
    public void startTask(Long taskId) {
        domainService.startTask(taskId);
        String eventId = UUID.randomUUID().toString();
        saveOutboxEvent(
            "TASK",
            taskId,
            "TASK_STARTED",
            "task.started",
            String.valueOf(taskId),
            eventId,
            eventPayloadFactory.serializeTaskStarted(taskId, eventId)
        );
    }

    @Transactional
    public void completeTask(Long taskId, Integer qualified, Integer defective) {
        domainService.completeTask(taskId, qualified, defective);
        String eventId = UUID.randomUUID().toString();
        saveOutboxEvent(
            "TASK",
            taskId,
            "TASK_COMPLETED",
            "task.completed",
            String.valueOf(taskId),
            eventId,
            eventPayloadFactory.serializeTaskCompleted(taskId, qualified, defective, eventId)
        );
    }

    @Transactional
    public void reportEquipmentBreakdown(Long equipmentId) {
        domainService.reportEquipmentBreakdown(equipmentId);
        String eventId = UUID.randomUUID().toString();
        saveOutboxEvent(
            "EQUIPMENT",
            equipmentId,
            "EQUIPMENT_BREAKDOWN",
            "equipment.breakdown",
            String.valueOf(equipmentId),
            eventId,
            eventPayloadFactory.serializeEquipmentBreakdown(equipmentId, eventId)
        );
    }

    @Transactional
    public void repairEquipment(Long equipmentId) {
        domainService.repairEquipment(equipmentId);
        String eventId = UUID.randomUUID().toString();
        saveOutboxEvent(
            "EQUIPMENT",
            equipmentId,
            "EQUIPMENT_REPAIRED",
            "equipment.repaired",
            String.valueOf(equipmentId),
            eventId,
            eventPayloadFactory.serializeEquipmentRepaired(equipmentId, eventId)
        );
    }

    private void saveOutboxEvent(String aggregateType, Long aggregateId, String eventType,
                                 String topic, String eventKey, String eventId, String payload) {
        LocalDateTime now = LocalDateTime.now();
        OutboxEventDO outbox = OutboxEventDO.builder()
            .id(IdWorker.getId())
            .eventId(eventId)
            .aggregateType(aggregateType)
            .aggregateId(String.valueOf(aggregateId))
            .eventType(eventType)
            .topic(topic)
            .eventKey(eventKey)
            .payload(payload)
            .status(OutboxEventDO.STATUS_PENDING)
            .attempts(0)
            .createdAt(now)
            .updatedAt(now)
            .build();
        if (outboxEventMapper.insert(outbox) != 1) {
            throw new IllegalStateException("Failed to persist MES outbox event: " + eventId);
        }
        log.info("MES outbox event persisted: eventId={}, eventType={}, aggregateId={}",
            eventId, eventType, aggregateId);
    }
}
