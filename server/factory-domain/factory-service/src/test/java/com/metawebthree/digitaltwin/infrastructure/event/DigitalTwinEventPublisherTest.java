package com.metawebthree.digitaltwin.infrastructure.event;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.digitaltwin.domain.entity.Alert;
import com.metawebthree.digitaltwin.domain.entity.Device;
import com.metawebthree.digitaltwin.domain.entity.Workshop;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.kafka.support.SendResult;

import java.time.LocalDateTime;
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

    private Device device() {
        Device device = new Device();
        device.setId(10L);
        device.setDeviceCode("AGV-001");
        device.setDeviceName("AGV one");
        device.setDeviceType("AGV");
        device.setWorkshopId("WS-01");
        device.setProductionLineId("LINE-01");
        device.setStatus(Device.DeviceStatus.OFFLINE);
        device.setPositionX(1.0);
        device.setPositionY(2.0);
        device.setPositionZ(3.0);
        device.setRotationY(90.0);
        device.setSource(Device.DeviceSource.REAL);
        device.setCreatedAt(LocalDateTime.parse("2026-12-24T10:00:00"));
        device.setUpdatedAt(LocalDateTime.parse("2026-12-24T10:00:00"));
        return device;
    }

    private Workshop workshop() {
        Workshop workshop = new Workshop();
        workshop.setId(20L);
        workshop.setWorkshopCode("WS-01");
        workshop.setWorkshopName("Assembly");
        workshop.setDescription("Assembly workshop");
        workshop.setStatus(Workshop.WorkshopStatus.OPERATING);
        workshop.setArea(1200);
        workshop.setLocation("North building");
        workshop.setCenterX(10.0);
        workshop.setCenterY(20.0);
        workshop.setWidth(30.0);
        workshop.setLength(40.0);
        workshop.setCreatedAt(LocalDateTime.parse("2026-12-24T10:00:00"));
        workshop.setUpdatedAt(LocalDateTime.parse("2026-12-24T10:00:00"));
        return workshop;
    }

    private Alert alert() {
        Alert alert = new Alert();
        alert.setId(1L);
        alert.setAlertCode("ALERT-001");
        alert.setDeviceCode("PLC-001");
        alert.setWorkshopId("WS-01");
        alert.setLevel(Alert.AlertLevel.CRITICAL);
        alert.setType(Alert.AlertType.DEVICE_ERROR);
        alert.setStatus(Alert.AlertStatus.TRIGGERED);
        alert.setTitle("PLC error");
        alert.setDescription("Communication lost");
        alert.setOccurredAt(LocalDateTime.parse("2026-12-24T10:00:00"));
        alert.setCreatedAt(LocalDateTime.parse("2026-12-24T10:00:00"));
        return alert;
    }

    @Test
    void publishDoesNotPropagateSynchronousSendFailure() {
        when(kafkaTemplate.send(anyString(), anyString()))
            .thenThrow(new RuntimeException("broker unavailable"));

        assertDoesNotThrow(() -> publisher.publishDeviceRegistered(device()));
    }

    @Test
    void publishDoesNotPropagateFailedFuture() {
        CompletableFuture<SendResult<String, String>> failed = new CompletableFuture<>();
        failed.completeExceptionally(new RuntimeException("send timeout"));
        when(kafkaTemplate.send(anyString(), anyString())).thenReturn(failed);

        assertDoesNotThrow(() -> publisher.publishAlertCreated(alert()));
    }

    @Test
    void publishSucceedsWithHealthyTemplate() {
        when(kafkaTemplate.send(anyString(), anyString())).thenReturn(completed());

        assertDoesNotThrow(() -> publisher.publishWorkshopCreated(workshop()));
    }

    @Test
    @SuppressWarnings("unchecked")
    void publishedDeviceRegistrationContainsCompleteSnapshot() throws Exception {
        when(kafkaTemplate.send(anyString(), anyString())).thenReturn(completed());

        publisher.publishDeviceRegistered(device());

        ArgumentCaptor<String> jsonCaptor = ArgumentCaptor.forClass(String.class);
        verify(kafkaTemplate).send(anyString(), jsonCaptor.capture());
        Map<String, Object> payload = new ObjectMapper().readValue(jsonCaptor.getValue(), Map.class);
        assertEquals(10, payload.get("id"));
        assertEquals("AGV-001", payload.get("deviceCode"));
        assertEquals("AGV one", payload.get("deviceName"));
        assertEquals("WS-01", payload.get("workshopId"));
        assertEquals(1.0, payload.get("positionX"));
        assertEquals(90.0, payload.get("rotation"));
    }

    @Test
    @SuppressWarnings("unchecked")
    void publishedAlertContainsFieldsRequiredByLiveClients() throws Exception {
        when(kafkaTemplate.send(anyString(), anyString())).thenReturn(completed());

        publisher.publishAlertCreated(alert());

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
    void publishedAlertAcknowledgementContainsActorAndTimestamp() throws Exception {
        when(kafkaTemplate.send(anyString(), anyString())).thenReturn(completed());
        Alert alert = alert();
        alert.acknowledge("operator");

        publisher.publishAlertAcknowledged(alert);

        ArgumentCaptor<String> jsonCaptor = ArgumentCaptor.forClass(String.class);
        verify(kafkaTemplate).send(anyString(), jsonCaptor.capture());
        Map<String, Object> payload = new ObjectMapper().readValue(jsonCaptor.getValue(), Map.class);
        assertEquals("ACKNOWLEDGED", payload.get("status"));
        assertEquals("operator", payload.get("acknowledgedBy"));
        assertNotNull(payload.get("acknowledgedAt"));
    }

    @Test
    @SuppressWarnings("unchecked")
    void publishedAlertResolutionContainsSolutionAndActor() throws Exception {
        when(kafkaTemplate.send(anyString(), anyString())).thenReturn(completed());
        Alert alert = alert();
        alert.resolve("replaced cable", "technician");

        publisher.publishAlertResolved(alert);

        ArgumentCaptor<String> jsonCaptor = ArgumentCaptor.forClass(String.class);
        verify(kafkaTemplate).send(anyString(), jsonCaptor.capture());
        Map<String, Object> payload = new ObjectMapper().readValue(jsonCaptor.getValue(), Map.class);
        assertEquals("RESOLVED", payload.get("status"));
        assertEquals("replaced cable", payload.get("solution"));
        assertEquals("technician", payload.get("resolvedBy"));
        assertNotNull(payload.get("resolvedAt"));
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

        publisher.publishAlertCreated(alert());

        ArgumentCaptor<String> topicCaptor = ArgumentCaptor.forClass(String.class);
        ArgumentCaptor<String> jsonCaptor = ArgumentCaptor.forClass(String.class);
        verify(kafkaTemplate).send(topicCaptor.capture(), jsonCaptor.capture());
        assertEquals("digital-twin.alert.created", topicCaptor.getValue());

        Map<String, Object> payload = new ObjectMapper().readValue(jsonCaptor.getValue(), Map.class);
        assertNotNull(payload.get("eventId"));
        assertEquals("ALERT_CREATED", payload.get("eventType"));
        assertNotNull(payload.get("timestamp"));
    }
}
