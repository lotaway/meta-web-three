package com.metawebthree.event;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.datatype.jsr310.JavaTimeModule;
import org.junit.jupiter.api.Test;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class KafkaEventConsumerTest {

    private final ObjectMapper objectMapper = new ObjectMapper().registerModule(new JavaTimeModule());

    @Test
    void typedEventRetainsSubclassFields() throws Exception {
        KafkaEventConsumer consumer = new KafkaEventConsumer(objectMapper);
        AtomicReference<OrderCreatedEvent> received = new AtomicReference<>();
        CountDownLatch latch = new CountDownLatch(1);
        consumer.<OrderCreatedEvent>subscribe(EventType.ORDER_CREATED, event -> {
            received.set(event);
            latch.countDown();
        });

        OrderCreatedEvent source = new OrderCreatedEvent();
        source.setEventType(EventType.ORDER_CREATED);
        source.setOrderId("order-1");
        source.setTotalAmount(java.math.BigDecimal.TEN);

        consumer.consume(objectMapper.writeValueAsString(source));

        assertThat(latch.await(2, TimeUnit.SECONDS)).isTrue();
        assertThat(received.get()).isInstanceOf(OrderCreatedEvent.class);
        assertThat(received.get().getOrderId()).isEqualTo("order-1");
        assertThat(received.get().getTotalAmount()).isEqualByComparingTo(java.math.BigDecimal.TEN);
    }

    @Test
    void baseEventIsUsedForTypesWithoutPayloadClass() throws Exception {
        KafkaEventConsumer consumer = new KafkaEventConsumer(objectMapper);
        AtomicReference<BaseEvent> received = new AtomicReference<>();
        CountDownLatch latch = new CountDownLatch(1);
        consumer.subscribe(EventType.USER_REGISTERED, event -> {
            received.set(event);
            latch.countDown();
        });

        BaseEvent source = new BaseEvent();
        source.setEventType(EventType.USER_REGISTERED);
        consumer.consume(objectMapper.writeValueAsString(source));

        assertThat(latch.await(2, TimeUnit.SECONDS)).isTrue();
        assertThat(received.get().getEventType()).isEqualTo(EventType.USER_REGISTERED);
    }

    @Test
    void malformedMessageThrowsTypedException() {
        KafkaEventConsumer consumer = new KafkaEventConsumer(objectMapper);
        assertThatThrownBy(() -> consumer.consume("not json"))
            .isInstanceOf(EventDeserializationException.class)
            .hasMessageContaining("Invalid event JSON");
    }

    @Test
    void unknownEventTypeThrowsTypedException() {
        KafkaEventConsumer consumer = new KafkaEventConsumer(objectMapper);
        assertThatThrownBy(() -> consumer.consume("{\"eventType\":\"UNKNOWN\"}"))
            .isInstanceOf(EventDeserializationException.class)
            .hasMessageContaining("Unknown eventType");
    }
}
