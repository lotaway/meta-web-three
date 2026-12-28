package com.metawebthree.aiwarehouse.infrastructure.algorithm;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.aiwarehouse.domain.entity.WarehouseCapability;
import com.metawebthree.aiwarehouse.infrastructure.router.FallbackRouter.AlgorithmFallback;
import org.springframework.stereotype.Component;

import java.util.Arrays;
import java.util.DoubleSummaryStatistics;
import java.util.List;
import java.util.Map;

@Component
public class AnomalyDetectionFallback implements AlgorithmFallback {

    private final ObjectMapper objectMapper = new ObjectMapper();
    private static final double SIGMA_THRESHOLD = 3.0;

    @Override
    public WarehouseCapability getCapability() {
        return WarehouseCapability.ANOMALY_DETECTION;
    }

    @Override
    public Object execute(String payload) {
        List<Double> sensorData = parseSensorData(payload);
        
        if (sensorData.size() < 5) {
            throw new IllegalArgumentException("At least five sensor readings are required");
        }
        
        double currentValue = getCurrentValue(sensorData);
        DoubleSummaryStatistics stats = sensorData.stream()
            .mapToDouble(Double::doubleValue)
            .summaryStatistics();
        
        double mean = stats.getAverage();
        double stdDev = calculateStdDev(sensorData, mean);
        double lowerBound = mean - SIGMA_THRESHOLD * stdDev;
        double upperBound = mean + SIGMA_THRESHOLD * stdDev;
        
        boolean isAnomaly = currentValue < lowerBound || currentValue > upperBound;
        AnomalyType anomalyType = determineAnomalyType(currentValue, mean, stdDev);
        
        return buildAnomalyResult(isAnomaly, anomalyType,
            new double[]{lowerBound, upperBound});
    }

    private List<Double> parseSensorData(String payload) {
        if (payload == null || payload.isBlank()) throw new IllegalArgumentException("Sensor data is required");
        try {
            Map<String, Object> request = objectMapper.readValue(payload, new TypeReference<>() {});
            Object values = request.get("sensorData");
            if (values instanceof List<?> items) return items.stream().map(this::parseValue).toList();
            if (values instanceof String series) return parseSeries(series);
            throw new IllegalArgumentException("Sensor data must be a numeric list");
        } catch (com.fasterxml.jackson.core.JsonProcessingException error) {
            throw new IllegalArgumentException("Sensor data payload is invalid", error);
        }
    }

    private List<Double> parseSeries(String series) {
        return Arrays.stream(series.split(","))
            .map(String::trim)
            .map(Double::parseDouble)
            .map(this::parseValue)
            .toList();
    }

    private double parseValue(Object value) {
        double parsed = Double.parseDouble(String.valueOf(value));
        if (!Double.isFinite(parsed)) throw new IllegalArgumentException("Sensor readings must be finite");
        return parsed;
    }

    private double getCurrentValue(List<Double> data) {
        return data.get(data.size() - 1);
    }

    private double calculateStdDev(List<Double> data, double mean) {
        double variance = data.stream()
            .mapToDouble(d -> Math.pow(d - mean, 2))
            .average()
            .orElse(0.0);
        return Math.sqrt(variance);
    }

    private AnomalyType determineAnomalyType(double current, double mean, double stdDev) {
        double zScore = (current - mean) / stdDev;
        if (zScore > SIGMA_THRESHOLD) {
            return AnomalyType.SPIKE;
        } else if (zScore < -SIGMA_THRESHOLD) {
            return AnomalyType.DROP;
        } else {
            return AnomalyType.NORMAL;
        }
    }

    private Object buildAnomalyResult(boolean isAnomaly, AnomalyType anomalyType,
            double[] bounds) {
        if (bounds != null) {
            return String.format(
                "{\"isAnomaly\":%b,\"anomalyType\":\"%s\",\"lowerBound\":%.2f,"
                + "\"upperBound\":%.2f,\"method\":\"3sigma_threshold\",\"confidence\":0.85}",
                isAnomaly, anomalyType.name(), bounds[0], bounds[1]
            );
        }
        return String.format(
            "{\"isAnomaly\":%b,\"anomalyType\":\"%s\",\"method\":\"3sigma_threshold\"}",
            isAnomaly, anomalyType.name()
        );
    }
}