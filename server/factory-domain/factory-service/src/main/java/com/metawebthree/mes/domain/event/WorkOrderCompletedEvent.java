package com.metawebthree.mes.domain.event;

public class WorkOrderCompletedEvent extends MesEvent {
    private final Long workOrderId;

    public WorkOrderCompletedEvent(Long workOrderId) {
        this(workOrderId, java.util.UUID.randomUUID().toString());
    }

    public WorkOrderCompletedEvent(Long workOrderId, String eventId) {
        super(MesEventType.WORK_ORDER_COMPLETED, eventId);
        this.workOrderId = workOrderId;
    }

    public Long getWorkOrderId() {
        return workOrderId;
    }
}
