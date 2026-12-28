package com.metawebthree.mes.domain.event;

public class TaskStartedEvent extends MesEvent {
    private final Long taskId;

    public TaskStartedEvent(Long taskId) {
        this(taskId, java.util.UUID.randomUUID().toString());
    }

    public TaskStartedEvent(Long taskId, String eventId) {
        super(MesEventType.TASK_STARTED, eventId);
        this.taskId = taskId;
    }

    public Long getTaskId() {
        return taskId;
    }
}
