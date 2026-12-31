package com.metawebthree.digitaltwin.kafka;

import com.metawebthree.digitaltwin.application.ai.WarehouseAIService;
import com.metawebthree.digitaltwin.interfaces.websocket.DigitalTwinWebSocketHandler;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.test.util.ReflectionTestUtils;

import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.never;

@ExtendWith(MockitoExtension.class)
class DigitalTwinKafkaConsumerTest {

    @Mock private DigitalTwinWebSocketHandler webSocketHandler;
    @Mock private WarehouseAIService aiService;
    @Mock private ProcessedDigitalTwinEventStore processedEventStore;

    private DigitalTwinKafkaConsumer consumer;

    @BeforeEach
    void setUp() {
        consumer = new DigitalTwinKafkaConsumer(webSocketHandler, aiService, processedEventStore);
        org.mockito.Mockito.when(processedEventStore.markProcessed(org.mockito.ArgumentMatchers.anyString(),
                org.mockito.ArgumentMatchers.eq("digital-twin"), org.mockito.ArgumentMatchers.anyString())).thenReturn(true);
        ReflectionTestUtils.setField(consumer, "topicPrefix", "digital-twin");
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
    void duplicateEventIsNotBroadcastAgain() {
        org.mockito.Mockito.when(processedEventStore.markProcessed(
                "alert.created:evt-1", "digital-twin", "alert.created")).thenReturn(false);

        consumer.consumeAlertCreated("{\\"eventId\\":\\"evt-1\\",\\"alertCode\\":\\"ALERT-1\\"}");

        verify(webSocketHandler, never()).broadcast(org.mockito.ArgumentMatchers.anyMap());
    }

    @Test
    void prefixedTopicIsDispatchedToTheSameHandler() {
        // A topic delivered with the configured prefix must resolve to the
        // same logical handler as the unprefixed topic.
        ReflectionTestUtils.invokeMethod(
            consumer, "processMessage",
            "digital-twin.device.status.changed",
            "{\"deviceCode\":\"AGV-001\",\"status\":\"RUNNING\"}");

        @SuppressWarnings("unchecked")
        ArgumentCaptor<Map<String, Object>> captor = ArgumentCaptor.forClass(Map.class);
        verify(webSocketHandler).broadcast(captor.capture());
        assertThat(captor.getValue().get("type")).isEqualTo("DEVICE_STATUS_CHANGED");
    }
}
