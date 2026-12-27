package com.metawebthree.mes.application.telemetry;

import com.metawebthree.mes.application.telemetry.port.TelemetryFailureRecorder;
import com.metawebthree.mes.domain.entity.scada.TelemetryFailure;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.mes.domain.entity.scada.TelemetryMetric;
import com.metawebthree.mes.domain.telemetry.TelemetryPoint;
import com.metawebthree.mes.domain.repository.scada.TelemetryFailureRepository;
import com.metawebthree.mes.domain.service.scada.ScadaDomainService;
import com.metawebthree.mes.domain.telemetry.TelemetryNormalizer;
import org.springframework.stereotype.Service;

import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.util.List;
import java.util.Map;
import java.util.Optional;

@Service
public class TelemetryFailureService implements TelemetryFailureRecorder {

    private static final String STATUS_OPEN = "OPEN";

    private final TelemetryFailureRepository repository;
    private final ObjectMapper objectMapper;
    private final TelemetryNormalizer normalizer;
    private final ScadaDomainService scadaDomainService;

    public TelemetryFailureService(TelemetryFailureRepository repository, ObjectMapper objectMapper,
                                   TelemetryNormalizer normalizer, ScadaDomainService scadaDomainService) {
        this.repository = repository;
        this.objectMapper = objectMapper;
        this.normalizer = normalizer;
        this.scadaDomainService = scadaDomainService;
    }

    @Override
    public void record(String sourceName, String topic, String payload, String pointPayload,
                       String failureStage, Throwable error) {
        TelemetryFailure failure = new TelemetryFailure();
        failure.setSourceName(sourceName);
        failure.setTopic(topic);
        failure.setPayload(payload);
        failure.setPointPayload(pointPayload);
        failure.setFailureStage(failureStage);
        failure.setErrorMessage(formatError(error));
        failure.setStatus(STATUS_OPEN);
        failure.setReceivedAt(LocalDateTime.now());
        repository.save(failure);
    }

    public List<TelemetryFailure> findOpen(int limit) {
        return repository.findOpen(limit);
    }

    public Optional<ReplayResult> replay(Long id, String replayedBy) {
        if (replayedBy == null || replayedBy.isBlank()) {
            throw new IllegalArgumentException("Replay operator is required");
        }
        Optional<TelemetryFailure> candidate = repository.findOpenById(id);
        if (candidate.isEmpty()) return Optional.empty();
        TelemetryFailure failure = candidate.get();
        List<TelemetryPoint> points = readReplayPoints(failure);
        if (points.isEmpty()) {
            throw new IllegalStateException("Telemetry failure contains no replayable points: " + id);
        }
        for (TelemetryPoint point : points) {
            TelemetryMetric metric = new TelemetryMetric();
            metric.setMetricCode(point.pointKey());
            metric.setMetricName(point.pointKey());
            metric.setValue(point.value());
            metric.setUnit(point.unit());
            metric.setQuality(point.quality());
            LocalDateTime collectTime = LocalDateTime.ofInstant(point.timestamp(), ZoneOffset.UTC);
            scadaDomainService.ingestMetrics(
                point.equipmentCode(), failure.getSourceName(), List.of(metric), collectTime, point.eventId());
        }
        String note = "Replayed successfully: " + points.size() + " telemetry point(s)";
        if (!repository.resolve(id, replayedBy, note)) {
            throw new IllegalStateException("Telemetry failure was resolved concurrently: " + id);
        }
        return Optional.of(new ReplayResult(id, points.size(), "RESOLVED"));
    }

    private List<TelemetryPoint> readReplayPoints(TelemetryFailure failure) {
        try {
            if (failure.getPointPayload() != null && !failure.getPointPayload().isBlank()) {
                TelemetryPoint point = objectMapper.readValue(failure.getPointPayload(), TelemetryPoint.class);
                if (point == null) throw new IllegalStateException("Telemetry failure point payload is empty");
                return List.of(point);
            }
            if (failure.getPayload() == null || failure.getPayload().isBlank()) {
                throw new IllegalStateException("Telemetry failure has no source payload: " + failure.getId());
            }
            Map<String, Object> payload = objectMapper.readValue(
                failure.getPayload(),
                objectMapper.getTypeFactory().constructMapType(Map.class, String.class, Object.class));
            if (payload == null) throw new IllegalStateException("Telemetry failure source payload is empty");
            return normalizer.normalize(failure.getTopic(), payload);
        } catch (JsonProcessingException e) {
            throw new IllegalStateException("Failed to decode telemetry failure for replay: " + failure.getId(), e);
        }
    }

    public boolean resolve(Long id, String resolvedBy, String resolutionNote) {
        return repository.resolve(id, resolvedBy, resolutionNote);
    }

    public record ReplayResult(Long failureId, int replayedPoints, String status) {
    }

    private String formatError(Throwable error) {
        if (error == null) return "Unknown telemetry failure";
        String message = error.getClass().getSimpleName() + ": " + error.getMessage();
        return message.substring(0, Math.min(message.length(), 2000));
    }
}
