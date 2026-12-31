package com.metawebthree.live.domain.ports;

import java.math.BigDecimal;

public interface OrderPort {
    Long createOrder(Long userId, Long productId, Long skuId, String skuCode,
            Integer quantity, Long shippingAddressId, Long promotionId,
            BigDecimal unitPrice, String idempotencyKey);
    void cancelOrder(Long orderId);
    void refundOrder(Long orderId, Long userId, String reason);
}
