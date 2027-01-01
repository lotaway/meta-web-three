package com.metawebthree.mes.domain.telemetry;

import java.time.Instant;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public final class TelemetryNormalizer {

    private final TelemetryMappingProperties properties;

    public TelemetryNormalizer(TelemetryMappingProperties properties) {
        this.properties = properties;
    }

    public List<TelemetryPoint> normalize(String topic, Map<String, Object> payload) {
        String equipmentCode = extractEquipmentCode(topic);
        if (equipmentCode == null) return List.of();
        String sourceEventId = extractEventId(payload);
        if (sourceEventId == null && payload.get(properties.getTimestampField()) == null) {
            throw new IllegalArgumentException("Telemetry payload must include an event ID or timestamp");
        }
        Instant timestamp = extractTimestamp(payload);
        String quality = extractQuality(payload);
        List<TelemetryPoint> points = new ArrayList<>();
        for (Map.Entry<String, Object> entry : payload.entrySet()) {
            if (isMetaField(entry.getKey())) continue;
            if (!(entry.getValue() instanceof Number)) continue;
            String pointKey = aliasOf(entry.getKey());
            Double value = ((Number) entry.getValue()).doubleValue();
            String unit = extractUnit(payload, entry.getKey());
            String eventId = sourceEventId != null
                ? TelemetryPoint.fromParts(topic, equipmentCode, sourceEventId, pointKey)
                : TelemetryPoint.fromParts(topic, equipmentCode, timestamp, pointKey, value, unit, quality);
            points.add(new TelemetryPoint(
                equipmentCode, pointKey, value, unit, quality, timestamp,
                eventId));
        }
        return points;
    }

    private boolean isMetaField(String key) {
        return key.equals(properties.getTimestampField())
            || key.equals(properties.getQualityField())
            || key.equals(properties.getEventIdField());
    }

    private String aliasOf(String key) {
        return properties.getPointAliases().getOrDefault(key, key);
    }

    private Instant extractTimestamp(Map<String, Object> payload) {
        Object raw = payload.get(properties.getTimestampField());
        if (raw instanceof Number) return Instant.ofEpochMilli(((Number) raw).longValue());
        if (raw instanceof String) {
            try {
                return Instant.parse((String) raw);
            } catch (DateTimeParseException e) {
                throw new IllegalArgumentException("Invalid telemetry timestamp: " + raw, e);
            }
        }
        if (raw == null) return Instant.now();
        throw new IllegalArgumentException("Unsupported telemetry timestamp value: " + raw);
    }

    private String extractEventId(Map<String, Object> payload) {
        Object raw = payload.get(properties.getEventIdField());
        if (raw == null) return null;
        String eventId = String.valueOf(raw).trim();
        return eventId.isEmpty() ? null : eventId;
    }

    private String extractQuality(Map<String, Object> payload) {
        Object raw = payload.get(properties.getQualityField());
        if (raw == null) return TelemetryPoint.QUALITY_GOOD;
        String key = String.valueOf(raw).toLowerCase();
        return properties.getQualityValues().getOrDefault(key, TelemetryPoint.QUALITY_GOOD);
    }

    private String extractUnit(Map<String, Object> payload, String pointKey) {
        Object units = payload.get(properties.getUnitField());
        if (units instanceof Map) {
            Object unit = ((Map<?, ?>) units).get(pointKey);
            return unit == null ? null : String.valueOf(unit);
        }
        return units == null ? null : String.valueOf(units);
    }

    private String extractEquipmentCode(String topic) {
        if (topic == null || topic.isBlank()) return null;
        String[] segments = topic.split("/");
        String segment = properties.getDeviceCodeSegment();
        if (segment != null && segment.matches("\\d+")) {
            int idx = Integer.parseInt(segment);
            return idx >= 0 && idx < segments.length ? segments[idx] : null;
        }
        if (segment != null && !segment.isBlank()) {
            int idx = indexOfSegment(segments, segment);
            if (idx >= 0 && idx + 1 < segments.length) return segments[idx + 1];
        }
        String fromPattern = matchTopicPattern(segments);
        if (fromPattern != null) return fromPattern;
        return segments.length >= 3 ? segments[segments.length - 2] : null;
    }

    private String matchTopicPattern(String[] segments) {
        for (String pattern : properties.getTopicPatterns()) {
            if (pattern == null || pattern.isBlank()) continue;
            String[] expected = pattern.split("/");
            if (expected.length != segments.length) continue;
            String captured = captureWildcard(expected, segments);
            if (captured != null) return captured;
        }
        return null;
    }

    private String captureWildcard(String[] expected, String[] actual) {
        String captured = null;
        for (int i = 0; i < expected.length; i++) {
            if ("+".equals(expected[i])) {
                if (captured == null) captured = actual[i];
            } else if (!expected[i].equals(actual[i])) {
                return null;
            }
        }
        return captured;
    }

    private int indexOfSegment(String[] segments, String target) {
        for (int i = 0; i < segments.length; i++) {
            if (target.equalsIgnoreCase(segments[i])) return i;
        }
        return -1;
    }
}
