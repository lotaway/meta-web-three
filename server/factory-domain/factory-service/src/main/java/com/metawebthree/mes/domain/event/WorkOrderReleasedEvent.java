package com.metawebthree.mes.domain.event;

public class WorkOrderReleasedEvent extends MesEvent {
    private final Long workOrderId;

    public WorkOrderReleasedEvent(Long workOrderId) {
        this(workOrderId, java.util.UUID.randomUUID().toString());
    }

    public WorkOrderReleasedEvent(Long workOrderId, String eventId) {
        super(MesEventType.WORK_ORDER_RELEASED, eventId);
        this.workOrderId = workOrderId;
    }

    public Long getWorkOrderId() {
        return workOrderId;
    }
}
