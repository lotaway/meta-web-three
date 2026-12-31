package com.metawebthree.groupbuying.domain.ports;

import java.math.BigDecimal;

public interface OrderPort {
    Long createOrder(Long userId, Long productId, Long skuId, String skuCode,
            Integer quantity, BigDecimal amount, Long shippingAddressId,
            Long promotionId, String idempotencyKey, String remark);
    void cancelOrder(Long orderId);
    void refundOrder(Long orderId, Long userId, String reason);
}
