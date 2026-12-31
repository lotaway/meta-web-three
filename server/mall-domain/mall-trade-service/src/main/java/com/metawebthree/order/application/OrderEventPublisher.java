package com.metawebthree.order.application;

import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.common.enums.ResponseStatus;
import com.metawebthree.event.EventType;
import com.metawebthree.event.OrderCreatedEvent;
import com.metawebthree.common.exception.BusinessException;
import com.metawebthree.order.domain.model.OutboxEventDO;
import com.metawebthree.order.infrastructure.persistence.mapper.OutboxEventMapper;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import java.math.BigDecimal;
import java.time.Instant;
import java.time.LocalDateTime;
import java.util.List;
import java.util.UUID;

/**
 * Order domain event publisher using Kafka.
 */
@Slf4j
@Component
public class OrderEventPublisher {

    private final OutboxEventMapper outboxEventMapper;
    private final ObjectMapper objectMapper;

    @Value("${event.kafka.topic.order-created:order.created}")
    private String orderCreatedTopic;

    public OrderEventPublisher(OutboxEventMapper outboxEventMapper,
                               ObjectMapper objectMapper) {
        this.outboxEventMapper = outboxEventMapper;
        this.objectMapper = objectMapper;
    }

    /**
     * Publish order created event.
     */
    public void publishOrderCreated(Long orderId, String orderNo, Long userId,
                                     BigDecimal totalAmount, String currency, String warehouseCode,
                                     List<OrderItemCreate> items, String promotionType, Long promotionId) {
        OrderCreatedEvent event = buildOrderCreatedEvent(
                orderId, orderNo, userId, totalAmount, currency, warehouseCode, items, promotionType, promotionId);
        persistToOutbox(orderCreatedTopic, orderNo, event, orderId.toString(), event.getEventId(),
            EventType.ORDER_CREATED.name());
    }

    private OrderCreatedEvent buildOrderCreatedEvent(Long orderId, String orderNo, Long userId,
            BigDecimal totalAmount, String currency, String warehouseCode, List<OrderItemCreate> items,
            String promotionType, Long promotionId) {
        Instant now = Instant.now();
        return OrderCreatedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.ORDER_CREATED)
            .timestamp(now)
            .correlationId(orderNo)
            .sourceService("order-service")
            .orderId(orderId.toString())
            .userId(userId.toString())
            .totalAmount(totalAmount)
            .currency(currency)
            .warehouseCode(warehouseCode)
            .promotionType(promotionType)
            .promotionId(promotionId)
            .orderTime(now)
            .items(mapItems(items))
            .build();
    }

    private List<OrderCreatedEvent.OrderItem> mapItems(List<OrderItemCreate> items) {
        return items.stream().map(this::mapItem).toList();
    }

    private OrderCreatedEvent.OrderItem mapItem(OrderItemCreate item) {
        return OrderCreatedEvent.OrderItem.builder()
            .productId(item.getProductId().toString())
            .productName(item.getProductName())
            .skuId(item.getSkuId() == null ? null : item.getSkuId().toString())
            .quantity(item.getQuantity())
            .unitPrice(item.getUnitPrice())
            .imageUrl(item.getImageUrl())
            .build();
    }

    private void persistToOutbox(String topic, String key, Object event, String aggregateId,
            String eventId, String eventType) {
        OutboxEventDO row = buildOutboxRow(topic, key, serialize(event), aggregateId, eventId, eventType);
        outboxEventMapper.insert(row);
        log.info("Order event stored in outbox: topic={}, key={}, eventId={}", topic, key, eventId);
    }

    private OutboxEventDO buildOutboxRow(String topic, String key, String payload, String aggregateId,
            String eventId, String eventType) {
        LocalDateTime now = LocalDateTime.now();
        return OutboxEventDO.builder()
            .id(IdWorker.getId())
            .eventId(eventId)
            .aggregateType("ORDER")
            .aggregateId(aggregateId)
            .eventType(eventType)
            .topic(topic)
            .eventKey(key)
            .payload(payload)
            .status(OutboxEventDO.STATUS_PENDING)
            .attempts(0)
            .createdAt(now)
            .updatedAt(now)
            .build();
    }

    private String serialize(Object event) {
        try {
            return objectMapper.writeValueAsString(event);
        } catch (JsonProcessingException error) {
            throw new BusinessException(ResponseStatus.SYSTEM_ERROR, "Failed to serialize order event: " + error.getMessage());
        }
    }

    // Legacy OrderItem for backward compatibility
    public static class OrderItem {
        private String productId;
        private String productName;
        private String skuId;
        private Integer quantity;
        private BigDecimal unitPrice;
        private String imageUrl;

        public static Builder builder() { return new Builder(); }
        public static class Builder {
            private final OrderItem item = new OrderItem();
            public Builder productId(String val) { item.productId = val; return this; }
            public Builder productName(String val) { item.productName = val; return this; }
            public Builder skuId(String val) { item.skuId = val; return this; }
            public Builder quantity(Integer val) { item.quantity = val; return this; }
            public Builder unitPrice(BigDecimal val) { item.unitPrice = val; return this; }
            public Builder imageUrl(String val) { item.imageUrl = val; return this; }
            public OrderItem build() { return item; }
        }

        public String getProductId() { return productId; }
        public String getProductName() { return productName; }
        public String getSkuId() { return skuId; }
        public Integer getQuantity() { return quantity; }
        public BigDecimal getUnitPrice() { return unitPrice; }
        public String getImageUrl() { return imageUrl; }
    }

    // Order item DTO for creation
    public static class OrderItemCreate {
        private Long productId;
        private String productName;
        private Long skuId;
        private Integer quantity;
        private BigDecimal unitPrice;
        private String imageUrl;

        public OrderItemCreate() {}

        public OrderItemCreate(Long productId, String productName, Long skuId, Integer quantity, BigDecimal unitPrice, String imageUrl) {
            this.productId = productId;
            this.productName = productName;
            this.skuId = skuId;
            this.quantity = quantity;
            this.unitPrice = unitPrice;
            this.imageUrl = imageUrl;
        }

        public Long getProductId() { return productId; }
        public void setProductId(Long productId) { this.productId = productId; }
        public String getProductName() { return productName; }
        public void setProductName(String productName) { this.productName = productName; }
        public Long getSkuId() { return skuId; }
        public void setSkuId(Long skuId) { this.skuId = skuId; }
        public Integer getQuantity() { return quantity; }
        public void setQuantity(Integer quantity) { this.quantity = quantity; }
        public BigDecimal getUnitPrice() { return unitPrice; }
        public void setUnitPrice(BigDecimal unitPrice) { this.unitPrice = unitPrice; }
        public String getImageUrl() { return imageUrl; }
        public void setImageUrl(String imageUrl) { this.imageUrl = imageUrl; }
    }
}