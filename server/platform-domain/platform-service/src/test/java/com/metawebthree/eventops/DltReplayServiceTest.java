package com.metawebthree.eventops;

import java.time.Duration;
import java.util.List;
import java.util.Map;

import org.apache.kafka.clients.consumer.Consumer;
import org.apache.kafka.clients.consumer.ConsumerFactory;
import org.apache.kafka.clients.consumer.ConsumerRecord;
import org.apache.kafka.clients.consumer.ConsumerRecords;
import org.apache.kafka.common.TopicPartition;
import org.junit.jupiter.api.Test;
import org.springframework.kafka.core.KafkaTemplate;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class DltReplayServiceTest {

    @Test
    void rejectsTopicsThatAreNotDeadLetterTopics() {
        ConsumerFactory<String, String> consumerFactory = mock(ConsumerFactory.class);
        KafkaTemplate<String, String> kafkaTemplate = mock(KafkaTemplate.class);
        DltReplayService service = new DltReplayService(consumerFactory, kafkaTemplate);

        assertThrows(IllegalArgumentException.class, () -> service.replay(
                new DltReplayRequest("orders", "orders", 10, true)));
    }

    @Test
    void rejectsReplayBatchesAboveTheConfiguredSafetyLimit() {
        ConsumerFactory<String, String> consumerFactory = mock(ConsumerFactory.class);
        KafkaTemplate<String, String> kafkaTemplate = mock(KafkaTemplate.class);
        DltReplayService service = new DltReplayService(consumerFactory, kafkaTemplate);

        assertThrows(IllegalArgumentException.class, () -> service.replay(
                new DltReplayRequest("orders-dlt", "orders", 101, false)));
    }

    @Test
    void skipsRecordsForOtherOriginalTopicsWithoutBlockingMatchingRecords() {
        ConsumerFactory<String, String> consumerFactory = mock(ConsumerFactory.class);
        Consumer<String, String> consumer = mock(Consumer.class);
        KafkaTemplate<String, String> kafkaTemplate = mock(KafkaTemplate.class);
        when(consumerFactory.createConsumer(anyString())).thenReturn(consumer);
        when(consumer.poll(any(Duration.class))).thenReturn(
                records(
                        record("orders-dlt", 0, 0, "inventory"),
                        record("orders-dlt", 0, 1, "orders")),
                new ConsumerRecords<>(Map.of()),
                new ConsumerRecords<>(Map.of()));

        DltReplayService service = new DltReplayService(consumerFactory, kafkaTemplate);
        DltReplayResult result = service.replay(new DltReplayRequest("orders-dlt", "orders", 10, true));

        assertEquals(1, result.selectedCount());
        assertEquals(0, result.replayedCount());
        assertEquals(1, result.records().size());
    }

    @Test
    void rejectsRecordsMissingTheirOriginalTopicHeader() {
        ConsumerFactory<String, String> consumerFactory = mock(ConsumerFactory.class);
        Consumer<String, String> consumer = mock(Consumer.class);
        KafkaTemplate<String, String> kafkaTemplate = mock(KafkaTemplate.class);
        when(consumerFactory.createConsumer(anyString())).thenReturn(consumer);
        when(consumer.poll(any(Duration.class))).thenReturn(records(
                new ConsumerRecord<>("orders-dlt", 0, 0, "event-0", "payload")));

        DltReplayService service = new DltReplayService(consumerFactory, kafkaTemplate);

        assertThrows(IllegalArgumentException.class, () -> service.replay(
                new DltReplayRequest("orders-dlt", "orders", 10, true)));
    }

    @Test
    void usesIndependentConsumerOffsetsForEachOriginalTopic() {
        ConsumerFactory<String, String> consumerFactory = mock(ConsumerFactory.class);
        Consumer<String, String> firstConsumer = mock(Consumer.class);
        Consumer<String, String> secondConsumer = mock(Consumer.class);
        KafkaTemplate<String, String> kafkaTemplate = mock(KafkaTemplate.class);
        when(consumerFactory.createConsumer(anyString())).thenReturn(firstConsumer, secondConsumer);
        when(firstConsumer.poll(any(Duration.class))).thenReturn(
                new ConsumerRecords<>(Map.of()), new ConsumerRecords<>(Map.of()));
        when(secondConsumer.poll(any(Duration.class))).thenReturn(
                new ConsumerRecords<>(Map.of()), new ConsumerRecords<>(Map.of()));

        DltReplayService service = new DltReplayService(consumerFactory, kafkaTemplate);
        service.replay(new DltReplayRequest("orders-dlt", "orders", 10, true));
        service.replay(new DltReplayRequest("orders-dlt", "inventory", 10, true));

        var groupIds = org.mockito.ArgumentCaptor.forClass(String.class);
        verify(consumerFactory, org.mockito.Mockito.times(2)).createConsumer(groupIds.capture());
        assertNotEquals(groupIds.getAllValues().get(0), groupIds.getAllValues().get(1));
    }

    private ConsumerRecords<String, String> records(ConsumerRecord<String, String>... records) {
        return new ConsumerRecords<>(Map.of(
                new TopicPartition("orders-dlt", 0), List.of(records)));
    }

    private ConsumerRecord<String, String> record(String dltTopic, int partition, long offset,
                                                   String originalTopic) {
        ConsumerRecord<String, String> record = new ConsumerRecord<>(
                dltTopic, partition, offset, "event-" + offset, "payload");
        record.headers().add("kafka_dlt-original-topic", originalTopic.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        return record;
    }
}
