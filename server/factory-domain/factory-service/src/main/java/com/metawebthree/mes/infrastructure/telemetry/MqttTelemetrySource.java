package com.metawebthree.mes.infrastructure.telemetry;

import com.fasterxml.jackson.databind.ObjectMapper;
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
    private final ObjectMapper objectMapper = new ObjectMapper();
    private Consumer<TelemetryPoint> consumer;

    public MqttTelemetrySource(MqttTelemetrySubscriber subscriber,
                               TelemetryNormalizer normalizer,
                               String sourceName) {
        this.subscriber = subscriber;
        this.normalizer = normalizer;
        this.sourceName = sourceName;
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
        Consumer<TelemetryPoint> target = consumer;
        if (target == null) {
            log.warn("Dropped MQTT telemetry from {} because no consumer is registered", topic);
            return;
        }
        points.forEach(point -> deliverPoint(target, topic, point));
    }

    private List<TelemetryPoint> normalize(String topic, String payload) {
        try {
            Map<String, Object> data = objectMapper.readValue(payload, Map.class);
            return normalizer.normalize(topic, data);
        } catch (Exception e) {
            log.error("Rejected invalid MQTT telemetry from {}", topic, e);
            return List.of();
        }
    }

    private void deliverPoint(Consumer<TelemetryPoint> target, String topic, TelemetryPoint point) {
        try {
            target.accept(point);
        } catch (RuntimeException e) {
            log.error("Telemetry consumer failed for MQTT message from {}", topic, e);
        }
    }
}
