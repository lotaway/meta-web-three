package com.metawebthree.mes.infrastructure.telemetry;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.mes.application.scada.port.TelemetryPayloadParser;
import org.springframework.stereotype.Component;

import java.util.Map;

@Component
public class JacksonTelemetryPayloadParser implements TelemetryPayloadParser {

    private final ObjectMapper objectMapper;

    public JacksonTelemetryPayloadParser(ObjectMapper objectMapper) {
        this.objectMapper = objectMapper;
    }

    @Override
    public Map<String, Object> parse(String payload) {
        try {
            return objectMapper.readValue(payload, new TypeReference<>() {});
        } catch (JsonProcessingException e) {
            throw new IllegalArgumentException("Invalid telemetry JSON payload", e);
        }
    }
}
