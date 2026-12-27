package com.metawebthree.mes.domain.telemetry;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.util.HexFormat;

public record TelemetryPoint(
    String equipmentCode,
    String pointKey,
    Double value,
    String unit,
    String quality,
    Instant timestamp,
    String eventId
) {
    public static final String QUALITY_GOOD = "GOOD";
    public static final String QUALITY_BAD = "BAD";

    public TelemetryPoint(String equipmentCode, String pointKey, Double value,
                          String unit, String quality, Instant timestamp) {
        this(equipmentCode, pointKey, value, unit, quality, timestamp,
            fromParts(equipmentCode, pointKey, value, unit, quality, timestamp));
    }

    public TelemetryPoint {
        quality = quality == null ? QUALITY_GOOD : quality;
        timestamp = timestamp == null ? Instant.now() : timestamp;
        eventId = eventId == null || eventId.isBlank()
            ? fromParts(equipmentCode, pointKey, value, unit, quality, timestamp)
            : eventId;
    }

    public static String fromParts(Object... parts) {
        StringBuilder identity = new StringBuilder();
        for (Object part : parts) {
            String value = String.valueOf(part);
            identity.append(value.length()).append(':').append(value);
        }
        return fromIdentity(identity.toString());
    }

    public static String fromIdentity(String identity) {
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256")
                .digest(identity.getBytes(StandardCharsets.UTF_8));
            return "sha256:" + HexFormat.of().formatHex(digest);
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 is unavailable", e);
        }
    }
}
