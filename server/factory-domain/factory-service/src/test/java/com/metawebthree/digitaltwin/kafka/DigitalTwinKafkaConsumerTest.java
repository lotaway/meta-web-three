package com.metawebthree.digitaltwin.kafka;

import com.metawebthree.digitaltwin.application.ai.WarehouseAIService;
import com.metawebthree.digitaltwin.interfaces.websocket.DigitalTwinWebSocketHandler;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.verify;

@ExtendWith(MockitoExtension.class)
class DigitalTwinKafkaConsumerTest {

    @Mock private DigitalTwinWebSocketHandler webSocketHandler;
    @Mock private WarehouseAIService aiService;

    private DigitalTwinKafkaConsumer consumer;

    @BeforeEach
    void setUp() {
        consumer = new DigitalTwinKafkaConsumer(webSocketHandler, aiService);
    }

    @Test
    void broadcastEnrichesPayloadWithEventIdAndType() {
        consumer.consumeAlertCreated("{\"alertCode\":\"ALERT-1\",\"level\":\"CRITICAL\"}");

        @SuppressWarnings("unchecked")
        ArgumentCaptor<Map<String, Object>> captor = ArgumentCaptor.forClass(Map.class);
        verify(webSocketHandler).broadcast(captor.capture());
        Map<String, Object> envelope = captor.getValue();
        assertThat(envelope.get("type")).isEqualTo("ALERT_CREATED");

        @SuppressWarnings("unchecked")
        Map<String, Object> data = (Map<String, Object>) envelope.get("data");
        assertThat(data.get("alertCode")).isEqualTo("ALERT-1");
        assertThat(data.get("eventId")).isNotNull();
        assertThat(data.get("eventType")).isEqualTo("ALERT_CREATED");
        assertThat(data.get("timestamp")).isNotNull();
    }

    @Test
    void prefixedTopicIsDispatchedToTheSameHandler() {
        // A topic delivered with the configured prefix must resolve to the
        // same logical handler as the unprefixed topic.
        consumer.consumeDeviceStatusChanged(
            "{\"deviceCode\":\"AGV-001\",\"status\":\"RUNNING\"}");

        @SuppressWarnings("unchecked")
        ArgumentCaptor<Map<String, Object>> captor = ArgumentCaptor.forClass(Map.class);
        verify(webSocketHandler).broadcast(captor.capture());
        assertThat(captor.getValue().get("type")).isEqualTo("DEVICE_STATUS_CHANGED");
    } 
    @Test
    void lifecycleEventsAreBroadcastToWebSocketClients() {
        consumer.consumeDeviceRegistered("{\"deviceCode\":\"AGV-001\"}");
        consumer.consumeWorkshopCreated("{\"workshopCode\":\"WS-01\"}");
        consumer.consumeProductionLineCreated("{\"lineCode\":\"LINE-01\"}");
        consumer.consumeAlertAcknowledged("{\"alertId\":1}");
        consumer.consumeAlertResolved("{\"alertId\":1}");

        @SuppressWarnings("unchecked")
        ArgumentCaptor<Map<String, Object>> captor = ArgumentCaptor.forClass(Map.class);
        org.mockito.Mockito.verify(webSocketHandler, org.mockito.Mockito.times(5)).broadcast(captor.capture());
        assertThat(captor.getAllValues()).extracting(value -> value.get("type"))
            .containsExactly(
                "DEVICE_REGISTERED",
                "WORKSHOP_CREATED",
                "PRODUCTION_LINE_CREATED",
                "ALERT_ACKNOWLEDGED",
                "ALERT_RESOLVED");
    }

}
