package com.metawebthree.mes.domain.event;

public class TaskCreatedEvent extends MesEvent {
    private final Long taskId;
    private final String taskNo;

    public TaskCreatedEvent(Long taskId, String taskNo) {
        this(taskId, taskNo, java.util.UUID.randomUUID().toString());
    }

    public TaskCreatedEvent(Long taskId, String taskNo, String eventId) {
        super(MesEventType.TASK_CREATED, eventId);
        this.taskId = taskId;
        this.taskNo = taskNo;
    }

    public Long getTaskId() {
        return taskId;
    }

    public String getTaskNo() {
        return taskNo;
    }
}
