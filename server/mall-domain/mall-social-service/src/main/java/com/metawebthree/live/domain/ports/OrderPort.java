package com.metawebthree.live.domain.ports;

public interface OrderPort {
    Long createOrder(Long userId, Long productId, Long skuId, String skuCode,
            Integer quantity, Long shippingAddressId, Long roomId);
}
