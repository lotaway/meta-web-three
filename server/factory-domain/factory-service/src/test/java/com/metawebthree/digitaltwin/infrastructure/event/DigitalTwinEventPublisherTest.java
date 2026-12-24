package com.metawebthree.digitaltwin.infrastructure.event;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.kafka.support.SendResult;

import java.util.Map;
import java.util.concurrent.CompletableFuture;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class DigitalTwinEventPublisherTest {

    @SuppressWarnings("unchecked")
    private final KafkaTemplate<String, String> kafkaTemplate = mock(KafkaTemplate.class);

    private final DigitalTwinEventPublisher publisher = new DigitalTwinEventPublisher(kafkaTemplate);

    private static CompletableFuture<SendResult<String, String>> completed() {
        return CompletableFuture.completedFuture(null);
    }

    @Test
    void publishDoesNotPropagateSynchronousSendFailure() {
        when(kafkaTemplate.send(anyString(), anyString()))
                .thenThrow(new RuntimeException("broker unavailable"));

        assertDoesNotThrow(() -> publisher.publishDeviceRegistered("AGV-001"));
    }

    @Test
    void publishDoesNotPropagateFailedFuture() {
        CompletableFuture<SendResult<String, String>> failed = new CompletableFuture<>();
        failed.completeExceptionally(new RuntimeException("send timeout"));
        when(kafkaTemplate.send(anyString(), anyString())).thenReturn(failed);

        assertDoesNotThrow(() -> publisher.publishAlertCreated(Map.ofEntries(
                Map.entry("alertId", 1L),
                Map.entry("alertCode", "ALERT-001"),
                Map.entry("level", "CRITICAL"),
                Map.entry("deviceCode", "PLC-001"),
                Map.entry("workshopId", "WS-01"),
                Map.entry("type", "DEVICE_ERROR"),
                Map.entry("title", "PLC error"),
                Map.entry("description", "Communication lost"),
                Map.entry("status", "TRIGGERED"),
                Map.entry("occurredAt", "2026-12-24T10:00:00"),
                Map.entry("createdAt", "2026-12-24T10:00:00"))));
    }

    @Test
    void publishSucceedsWithHealthyTemplate() {
        when(kafkaTemplate.send(anyString(), anyString())).thenReturn(completed());

        assertDoesNotThrow(() -> publisher.publishWorkshopCreated("WS-01"));
    }

    @Test
    @SuppressWarnings("unchecked")
    void publishedAlertContainsFieldsRequiredByLiveClients() throws Exception {
        when(kafkaTemplate.send(anyString(), anyString())).thenReturn(completed());

        publisher.publishAlertCreated(Map.ofEntries(
                Map.entry("alertId", 1L),
                Map.entry("alertCode", "ALERT-001"),
                Map.entry("deviceCode", "PLC-001"),
                Map.entry("workshopId", "WS-01"),
                Map.entry("level", "CRITICAL"),
                Map.entry("type", "DEVICE_ERROR"),
                Map.entry("title", "PLC error"),
                Map.entry("description", "Communication lost"),
                Map.entry("status", "TRIGGERED"),
                Map.entry("occurredAt", "2026-12-24T10:00:00"),
                Map.entry("createdAt", "2026-12-24T10:00:00")));

        ArgumentCaptor<String> jsonCaptor = ArgumentCaptor.forClass(String.class);
        verify(kafkaTemplate).send(anyString(), jsonCaptor.capture());
        Map<String, Object> payload = new ObjectMapper().readValue(jsonCaptor.getValue(), Map.class);
        assertEquals("PLC-001", payload.get("deviceCode"));
        assertEquals("WS-01", payload.get("workshopId"));
        assertEquals("DEVICE_ERROR", payload.get("type"));
        assertEquals("PLC error", payload.get("title"));
        assertEquals("Communication lost", payload.get("description"));
        assertEquals("TRIGGERED", payload.get("status"));
        assertEquals("2026-12-24T10:00:00", payload.get("occurredAt"));
    }

    @Test
    @SuppressWarnings("unchecked")
    void publishedProductionOutputContainsLiveStatistics() throws Exception {
        when(kafkaTemplate.send(anyString(), anyString())).thenReturn(completed());

        publisher.publishProductionOutputUpdated(Map.of(
                "lineCode", "LINE-01",
                "output", 120,
                "stats", Map.of("onlineDeviceCount", 5, "activeAlertCount", 2, "averageEfficiency", 92.5)));

        ArgumentCaptor<String> jsonCaptor = ArgumentCaptor.forClass(String.class);
        verify(kafkaTemplate).send(anyString(), jsonCaptor.capture());
        Map<String, Object> payload = new ObjectMapper().readValue(jsonCaptor.getValue(), Map.class);
        Map<String, Object> stats = (Map<String, Object>) payload.get("stats");
        assertEquals(5, stats.get("onlineDeviceCount"));
        assertEquals(2, stats.get("activeAlertCount"));
        assertEquals(92.5, stats.get("averageEfficiency"));
    }

    @Test
    @SuppressWarnings("unchecked")
    void publishedEventCarriesEventIdAndPrefixedTopic() throws Exception {
        when(kafkaTemplate.send(anyString(), anyString())).thenReturn(completed());

        publisher.publishAlertCreated(Map.ofEntries(
                Map.entry("alertId", 1L),
                Map.entry("alertCode", "ALERT-001"),
                Map.entry("deviceCode", "PLC-001"),
                Map.entry("workshopId", "WS-01"),
                Map.entry("level", "CRITICAL"),
                Map.entry("type", "DEVICE_ERROR"),
                Map.entry("title", "PLC error"),
                Map.entry("description", "Communication lost"),
                Map.entry("status", "TRIGGERED"),
                Map.entry("occurredAt", "2026-12-24T10:00:00"),
                Map.entry("createdAt", "2026-12-24T10:00:00")));

        ArgumentCaptor<String> topicCaptor = ArgumentCaptor.forClass(String.class);
        ArgumentCaptor<String> jsonCaptor = ArgumentCaptor.forClass(String.class);
        verify(kafkaTemplate).send(topicCaptor.capture(), jsonCaptor.capture());
        assertEquals("digital-twin.alert.created", topicCaptor.getValue());

        Map<String, Object> payload = new ObjectMapper().readValue(jsonCaptor.getValue(), Map.class);
        assertNotNull(payload.get("eventId"), "every published event must carry an eventId");
        assertEquals("ALERT_CREATED", payload.get("eventType"));
        assertNotNull(payload.get("timestamp"));
    }
}
