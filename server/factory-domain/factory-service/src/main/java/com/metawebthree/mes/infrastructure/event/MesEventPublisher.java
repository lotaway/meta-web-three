package com.metawebthree.mes.infrastructure.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.mes.domain.event.*;
import org.springframework.stereotype.Component;

@Component
public class MesEventPublisher {

    private final ObjectMapper objectMapper;

    public MesEventPublisher(ObjectMapper objectMapper) {
        this.objectMapper = objectMapper;
    }

    public String serializeWorkOrderCreated(Long workOrderId, String workOrderNo, String eventId) {
        return serialize(new WorkOrderCreatedEvent(workOrderId, workOrderNo, eventId));
    }

    public String serializeWorkOrderReleased(Long workOrderId, String eventId) {
        return serialize(new WorkOrderReleasedEvent(workOrderId, eventId));
    }

    public String serializeWorkOrderStarted(Long workOrderId, String eventId) {
        return serialize(new WorkOrderStartedEvent(workOrderId, eventId));
    }

    public String serializeWorkOrderCompleted(Long workOrderId, String eventId) {
        return serialize(new WorkOrderCompletedEvent(workOrderId, eventId));
    }

    public String serializeTaskCreated(Long taskId, String taskNo, String eventId) {
        return serialize(new TaskCreatedEvent(taskId, taskNo, eventId));
    }

    public String serializeTaskStarted(Long taskId, String eventId) {
        return serialize(new TaskStartedEvent(taskId, eventId));
    }

    public String serializeTaskCompleted(Long taskId, Integer qualified, Integer defective, String eventId) {
        return serialize(new TaskCompletedEvent(taskId, qualified, defective, eventId));
    }

    public String serializeEquipmentBreakdown(Long equipmentId, String eventId) {
        return serialize(new EquipmentBreakdownEvent(equipmentId, eventId));
    }

    public String serializeEquipmentRepaired(Long equipmentId, String eventId) {
        return serialize(new EquipmentRepairedEvent(equipmentId, eventId));
    }

    private String serialize(MesEvent event) {
        try {
            return objectMapper.writeValueAsString(event);
        } catch (JsonProcessingException error) {
            throw new IllegalStateException("Failed to serialize MES event: " + event.getEventType(), error);
        }
    }
}
