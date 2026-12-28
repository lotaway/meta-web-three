package com.metawebthree.mes.domain.event;

import java.time.Instant;
import java.util.UUID;

public abstract class MesEvent {
    private final MesEventType eventType;
    private final String eventId;
    private final Instant timestamp;

    protected MesEvent(MesEventType eventType) {
        this(eventType, UUID.randomUUID().toString());
    }

    protected MesEvent(MesEventType eventType, String eventId) {
        if (eventId == null || eventId.isBlank()) {
            throw new IllegalArgumentException("eventId is required");
        }
        this.eventType = eventType;
        this.eventId = eventId;
        this.timestamp = Instant.now();
    }

    public MesEventType getEventType() {
        return eventType;
    }

    public String getEventId() {
        return eventId;
    }

    public Instant getTimestamp() {
        return timestamp;
    }
}
