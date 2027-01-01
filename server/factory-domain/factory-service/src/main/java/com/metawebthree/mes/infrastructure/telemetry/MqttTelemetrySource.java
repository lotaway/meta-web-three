package com.metawebthree.mes.infrastructure.telemetry;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.mes.application.telemetry.port.TelemetryFailureRecorder;
import com.metawebthree.mes.domain.telemetry.TelemetryMappingProperties;
import com.metawebthree.mes.domain.telemetry.TelemetryNormalizer;
import com.metawebthree.mes.domain.telemetry.TelemetryPoint;
import com.metawebthree.mes.domain.telemetry.TelemetrySource;
import com.metawebthree.mes.domain.telemetry.TelemetrySourceException;
import com.metawebthree.mes.infrastructure.mqtt.MqttTelemetrySubscriber;
import lombok.extern.slf4j.Slf4j;
import org.springframework.dao.DataAccessResourceFailureException;
import org.springframework.dao.RecoverableDataAccessException;
import org.springframework.dao.TransientDataAccessException;
import org.springframework.web.client.ResourceAccessException;

import java.io.IOException;
import java.sql.SQLTransientException;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeoutException;
import java.util.function.Consumer;

@Slf4j
public class MqttTelemetrySource implements TelemetrySource {

    private final MqttTelemetrySubscriber subscriber;
    private final TelemetryNormalizer normalizer;
    private final String sourceName;
    private final ObjectMapper objectMapper = new ObjectMapper().findAndRegisterModules();
    private final TelemetryFailureRecorder failureService;
    private final TelemetryMappingProperties.Retry retry;
    private Consumer<TelemetryPoint> consumer;

    public MqttTelemetrySource(MqttTelemetrySubscriber subscriber,
                               TelemetryNormalizer normalizer,
                               String sourceName) {
        this(subscriber, normalizer, sourceName, null, new TelemetryMappingProperties.Retry());
    }

    public MqttTelemetrySource(MqttTelemetrySubscriber subscriber,
                               TelemetryNormalizer normalizer,
                               String sourceName,
                               TelemetryFailureRecorder failureService) {
        this(subscriber, normalizer, sourceName, failureService, new TelemetryMappingProperties.Retry());
    }

    public MqttTelemetrySource(MqttTelemetrySubscriber subscriber,
                               TelemetryNormalizer normalizer,
                               String sourceName,
                               TelemetryFailureRecorder failureService,
                               TelemetryMappingProperties.Retry retry) {
        this.subscriber = subscriber;
        this.normalizer = normalizer;
        this.sourceName = sourceName;
        this.failureService = failureService;
        this.retry = retry != null ? retry : new TelemetryMappingProperties.Retry();
    }

    @Override
    public String name() {
        return sourceName;
    }

    @Override
    public void connect() throws TelemetrySourceException {
        subscriber.connect();
    }

    @Override
    public void subscribe(Consumer<TelemetryPoint> consumer) throws TelemetrySourceException {
        this.consumer = consumer;
        subscriber.setMessageHandler(this::handleMessage);
    }

    @Override
    public List<TelemetryPoint> read() throws TelemetrySourceException {
        return List.of();
    }

    @Override
    public void close() {
        subscriber.disconnect();
    }

    private void handleMessage(String topic, String payload) {
        List<TelemetryPoint> points = normalize(topic, payload);
        if (points.isEmpty()) return;
        Consumer<TelemetryPoint> target = consumer;
        if (target == null) {
            IllegalStateException error = new IllegalStateException("No telemetry consumer is registered");
            recordFailure(topic, payload, null, "NO_CONSUMER", error);
            log.warn("Stored MQTT telemetry from {} because no consumer is registered", topic);
            return;
        }
        points.forEach(point -> deliverPoint(target, topic, payload, point));
    }

    private List<TelemetryPoint> normalize(String topic, String payload) {
        List<TelemetryPoint> points;
        try {
            Map<String, Object> data = objectMapper.readValue(payload, Map.class);
            points = normalizer.normalize(topic, data);
        } catch (Exception e) {
            recordFailure(topic, payload, null, "NORMALIZATION", e);
            log.error("Persisted invalid MQTT telemetry from {}", topic, e);
            return List.of();
        }
        if (points.isEmpty()) {
            IllegalArgumentException error = new IllegalArgumentException("MQTT payload contains no telemetry points");
            recordFailure(topic, payload, null, "NORMALIZATION", error);
            log.warn("Persisted MQTT telemetry without normalized points from {}", topic);
        }
        return points;
    }

    private void deliverPoint(Consumer<TelemetryPoint> target, String topic, String payload, TelemetryPoint point) {
        int maxAttempts = Math.max(1, Math.min(retry.getMaxAttempts(), 5));
        long delay = Math.max(0, Math.min(retry.getInitialDelayMs(), 2000));
        long maxDelay = Math.max(delay, Math.min(retry.getMaxDelayMs(), 10000));
        for (int attempt = 1; attempt <= maxAttempts; attempt++) {
            try {
                target.accept(point);
                return;
            } catch (RuntimeException e) {
                if (!isRetryable(e) || attempt == maxAttempts) {
                    String pointPayload = serializePoint(point, e);
                    recordFailure(topic, payload, pointPayload, "INGESTION", e);
                    log.error("Persisted failed MQTT telemetry point from {} after {} attempt(s)", topic, attempt, e);
                    return;
                }
                log.warn("Transient MQTT telemetry ingestion failure from {}; retrying attempt {}/{}: {}",
                    topic, attempt + 1, maxAttempts, e.getMessage());
                try {
                    Thread.sleep(delay);
                } catch (InterruptedException interrupted) {
                    Thread.currentThread().interrupt();
                    e.addSuppressed(interrupted);
                    String pointPayload = serializePoint(point, e);
                    recordFailure(topic, payload, pointPayload, "INGESTION", e);
                    log.error("Persisted interrupted MQTT telemetry retry from {}", topic, e);
                    return;
                }
                delay = Math.min(maxDelay, Math.max(delay + 1, delay * 2));
            }
        }
    }

    private boolean isRetryable(Throwable error) {
        for (Throwable current = error; current != null; current = current.getCause()) {
            if (current instanceof IllegalArgumentException) return false;
            if (current instanceof TransientDataAccessException
                || current instanceof RecoverableDataAccessException
                || current instanceof DataAccessResourceFailureException
                || current instanceof ResourceAccessException
                || current instanceof IOException
                || current instanceof SQLTransientException
                || current instanceof TimeoutException) {
                return true;
            }
        }
        return false;
    }

    private String serializePoint(TelemetryPoint point, RuntimeException cause) {
        try {
            return objectMapper.writeValueAsString(point);
        } catch (Exception e) {
            e.addSuppressed(cause);
            throw new IllegalStateException("Failed to serialize rejected telemetry point", e);
        }
    }

    private void recordFailure(String topic, String payload, String pointPayload,
                               String stage, Throwable error) {
        if (failureService == null) {
            throw new IllegalStateException("Telemetry failure recorder is not configured", error);
        }
        try {
            failureService.record(sourceName, topic, payload, pointPayload, stage, error);
        } catch (RuntimeException persistenceError) {
            persistenceError.addSuppressed(error);
            throw new IllegalStateException("Failed to persist MQTT telemetry failure", persistenceError);
        }
    }
}
