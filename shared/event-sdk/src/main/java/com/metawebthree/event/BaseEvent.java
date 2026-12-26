package com.metawebthree.event;

import com.fasterxml.jackson.annotation.JsonAnyGetter;
import com.fasterxml.jackson.annotation.JsonAnySetter;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;

import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;

@Data
@NoArgsConstructor
@SuperBuilder
public class BaseEvent {

    @Builder.Default
    protected String eventId = UUID.randomUUID().toString();
    protected EventType eventType;
    @Builder.Default
    protected Instant timestamp = Instant.now();
    protected String correlationId;
    protected String sourceService;
    @Builder.Default
    protected int version = 1;
    protected Long tenantId;

    @Builder.Default
    protected Map<String, Object> additionalProperties = new LinkedHashMap<>();

    public BaseEvent(String eventId, EventType eventType, Instant timestamp,
                     String correlationId, String sourceService, int version, Long tenantId) {
        this.eventId = eventId;
        this.eventType = eventType;
        this.timestamp = timestamp;
        this.correlationId = correlationId;
        this.sourceService = sourceService;
        this.version = version;
        this.tenantId = tenantId;
    }

    @JsonAnySetter
    public void addAdditionalProperty(String name, Object value) {
        if (additionalProperties == null) additionalProperties = new LinkedHashMap<>();
        additionalProperties.put(name, value);
    }

    @JsonAnyGetter
    public Map<String, Object> getAdditionalProperties() {
        if (additionalProperties == null) additionalProperties = new LinkedHashMap<>();
        return additionalProperties;
    }
}
