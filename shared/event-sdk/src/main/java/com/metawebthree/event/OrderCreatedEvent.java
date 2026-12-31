package com.metawebthree.event;

import lombok.experimental.SuperBuilder;
import lombok.Data;
import lombok.EqualsAndHashCode;
import lombok.NoArgsConstructor;
import lombok.AllArgsConstructor;
import java.math.BigDecimal;
import java.time.Instant;
import java.util.List;

/**
 * Event published when a new order is created.
 */
@Data
@EqualsAndHashCode(callSuper = true)
@NoArgsConstructor
@AllArgsConstructor
@SuperBuilder
public class OrderCreatedEvent extends BaseEvent {

    private String orderId;
    private String userId;
    private BigDecimal totalAmount;
    private String currency;
    private String warehouseCode;
    private String promotionType;
    private Long promotionId;
    private List<OrderItem> items;
    private String shippingAddress;
    private Instant orderTime;

    @Data
    @NoArgsConstructor
    @AllArgsConstructor
    @SuperBuilder
    public static class OrderItem {
        private String productId;
        private String productName;
        private String skuId;
        private Integer quantity;
        private BigDecimal unitPrice;
        private String imageUrl;
    }
}