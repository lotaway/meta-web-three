package com.metawebthree.eventops;

import org.junit.jupiter.api.Test;
import org.springframework.kafka.core.ConsumerFactory;
import org.springframework.kafka.core.KafkaTemplate;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verifyNoInteractions;

class DltReplayServiceTest {

    @Test
    void rejectsTopicsThatAreNotDeadLetterTopics() {
        ConsumerFactory<String, String> consumerFactory = mock(ConsumerFactory.class);
        KafkaTemplate<String, String> kafkaTemplate = mock(KafkaTemplate.class);
        DltReplayService service = new DltReplayService(consumerFactory, kafkaTemplate);

        assertThrows(IllegalArgumentException.class, () -> service.replay(
                new DltReplayRequest("orders", "orders", 10, true)));

        verifyNoInteractions(consumerFactory, kafkaTemplate);
    }

    @Test
    void rejectsReplayBatchesAboveTheConfiguredSafetyLimit() {
        ConsumerFactory<String, String> consumerFactory = mock(ConsumerFactory.class);
        KafkaTemplate<String, String> kafkaTemplate = mock(KafkaTemplate.class);
        DltReplayService service = new DltReplayService(consumerFactory, kafkaTemplate);

        assertThrows(IllegalArgumentException.class, () -> service.replay(
                new DltReplayRequest("orders-dlt", "orders", 101, false)));

        verifyNoInteractions(consumerFactory, kafkaTemplate);
    }
}
