package com.metawebthree.mes.domain.event;

public class WorkOrderCreatedEvent extends MesEvent {
    private final Long workOrderId;
    private final String workOrderNo;

    public WorkOrderCreatedEvent(Long workOrderId, String workOrderNo) {
        this(workOrderId, workOrderNo, java.util.UUID.randomUUID().toString());
    }

    public WorkOrderCreatedEvent(Long workOrderId, String workOrderNo, String eventId) {
        super(MesEventType.WORK_ORDER_CREATED, eventId);
        this.workOrderId = workOrderId;
        this.workOrderNo = workOrderNo;
    }

    public Long getWorkOrderId() {
        return workOrderId;
    }

    public String getWorkOrderNo() {
        return workOrderNo;
    }
}
