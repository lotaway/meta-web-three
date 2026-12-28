package com.metawebthree.mes.domain.event;

public class TaskCompletedEvent extends MesEvent {
    private final Long taskId;
    private final Integer qualifiedQuantity;
    private final Integer defectiveQuantity;

    public TaskCompletedEvent(Long taskId, Integer qualifiedQuantity, Integer defectiveQuantity) {
        this(taskId, qualifiedQuantity, defectiveQuantity, java.util.UUID.randomUUID().toString());
    }

    public TaskCompletedEvent(Long taskId, Integer qualifiedQuantity, Integer defectiveQuantity, String eventId) {
        super(MesEventType.TASK_COMPLETED, eventId);
        this.taskId = taskId;
        this.qualifiedQuantity = qualifiedQuantity;
        this.defectiveQuantity = defectiveQuantity;
    }

    public Long getTaskId() {
        return taskId;
    }

    public Integer getQualifiedQuantity() {
        return qualifiedQuantity;
    }

    public Integer getDefectiveQuantity() {
        return defectiveQuantity;
    }
}
