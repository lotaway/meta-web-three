package com.metawebthree.mes.domain.event;

public class WorkOrderStartedEvent extends MesEvent {
    private final Long workOrderId;

    public WorkOrderStartedEvent(Long workOrderId) {
        this(workOrderId, java.util.UUID.randomUUID().toString());
    }

    public WorkOrderStartedEvent(Long workOrderId, String eventId) {
        super(MesEventType.WORK_ORDER_STARTED, eventId);
        this.workOrderId = workOrderId;
    }

    public Long getWorkOrderId() {
        return workOrderId;
    }
}
