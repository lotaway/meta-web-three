package com.metawebthree.inventory.application;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.EventType;
import com.metawebthree.event.OrderCreatedEvent;
import com.metawebthree.inventory.application.dto.InventoryOperationResult;
import lombok.extern.slf4j.Slf4j;
import org.springframework.kafka.annotation.DltHandler;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.annotation.RetryableTopic;
import org.springframework.kafka.retrytopic.DltStrategy;
import org.springframework.retry.annotation.Backoff;
import org.springframework.stereotype.Component;

@Slf4j
@Component
public class OrderEventListener {

    static final String CONSUMER_GROUP = "inventory-service";

    private final InventoryApplicationService inventoryService;
    private final ProcessedEventStore processedEventStore;
    private final ObjectMapper objectMapper;

    public OrderEventListener(InventoryApplicationService inventoryService,
                               ProcessedEventStore processedEventStore,
                               ObjectMapper objectMapper) {
        this.inventoryService = inventoryService;
        this.processedEventStore = processedEventStore;
        this.objectMapper = objectMapper;
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = "order.created", groupId = CONSUMER_GROUP)
    public void onOrderCreated(String message) {
        String eventId = null;
        String orderId = null;
        try {
            OrderCreatedEvent event = objectMapper.readValue(message, OrderCreatedEvent.class);
            validate(event);
            eventId = event.getEventId();
            orderId = event.getOrderId();
            if (processedEventStore.isProcessed(eventId, CONSUMER_GROUP)) {
                log.info("Ignoring already processed order.created event: eventId={}", eventId);
                return;
            }
            reserveItems(event);
            processedEventStore.markProcessed(eventId, CONSUMER_GROUP);
        } catch (Exception error) {
            log.error("Failed to process order.created event: eventId={}, orderId={}",
                eventId, orderId, error);
            throw new IllegalStateException("Order created event processing failed", error);
        }
    }

    private void validate(OrderCreatedEvent event) {
        if (event.getEventType() != EventType.ORDER_CREATED) {
            throw new IllegalArgumentException("Unexpected order event type");
        }
        if (event.getEventId() == null || event.getEventId().isBlank()) {
            throw new IllegalArgumentException("eventId is required");
        }
        if (event.getOrderId() == null || event.getOrderId().isBlank()) {
            throw new IllegalArgumentException("orderId is required");
        }
        if (event.getItems() == null || event.getItems().isEmpty()) {
            throw new IllegalArgumentException("Order items are required");
        }
        for (OrderCreatedEvent.OrderItem item : event.getItems()) {
            if (item.getSkuId() == null || item.getSkuId().isBlank()
                || item.getQuantity() == null || item.getQuantity() <= 0) {
                throw new IllegalArgumentException("Order item SKU and positive quantity are required");
            }
        }
    }

    private void reserveItems(OrderCreatedEvent event) {
        for (OrderCreatedEvent.OrderItem item : event.getItems()) {
            InventoryOperationResult result = inventoryService.reserveInventory(
                Long.parseLong(item.getSkuId()),
                item.getQuantity(),
                event.getOrderId()
            );
            if (result == null || !result.isSuccess()) {
                throw new IllegalStateException(
                    "Inventory reservation failed for SKU " + item.getSkuId()
                    + ": " + (result == null ? "no result" : result.getMessage()));
            }
        }
    }

    @DltHandler
    public void onDeadLetter(String message) {
        log.error("order.created event moved to DLT: payloadLength={}", message == null ? 0 : message.length());
    }
}
