package com.metawebthree.mes.infrastructure.telemetry;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.mes.application.telemetry.port.TelemetryFailureRecorder;
import com.metawebthree.mes.domain.telemetry.TelemetryNormalizer;
import com.metawebthree.mes.domain.telemetry.TelemetryPoint;
import com.metawebthree.mes.domain.telemetry.TelemetrySource;
import com.metawebthree.mes.domain.telemetry.TelemetrySourceException;
import com.metawebthree.mes.infrastructure.mqtt.MqttTelemetrySubscriber;
import lombok.extern.slf4j.Slf4j;

import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

@Slf4j
public class MqttTelemetrySource implements TelemetrySource {

    private final MqttTelemetrySubscriber subscriber;
    private final TelemetryNormalizer normalizer;
    private final String sourceName;
    private final ObjectMapper objectMapper = new ObjectMapper().findAndRegisterModules();
    private final TelemetryFailureRecorder failureService;
    private Consumer<TelemetryPoint> consumer;

    public MqttTelemetrySource(MqttTelemetrySubscriber subscriber,
                               TelemetryNormalizer normalizer,
                               String sourceName) {
        this(subscriber, normalizer, sourceName, null);
    }

    public MqttTelemetrySource(MqttTelemetrySubscriber subscriber,
                               TelemetryNormalizer normalizer,
                               String sourceName,
                               TelemetryFailureRecorder failureService) {
        this.subscriber = subscriber;
        this.normalizer = normalizer;
        this.sourceName = sourceName;
        this.failureService = failureService;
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
        try {
            target.accept(point);
        } catch (RuntimeException e) {
            String pointPayload = serializePoint(point, e);
            recordFailure(topic, payload, pointPayload, "INGESTION", e);
            log.error("Persisted failed MQTT telemetry point from {}", topic, e);
        }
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
