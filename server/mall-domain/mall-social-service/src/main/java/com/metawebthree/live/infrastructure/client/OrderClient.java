package com.metawebthree.live.infrastructure.client;

import com.metawebthree.live.domain.ports.OrderPort;
import org.springframework.stereotype.Component;

@Component
public class OrderClient implements OrderPort {

    @Override
    public Long createOrder(Long userId, Long productId, Long skuId, String skuCode,
            Integer quantity, Long shippingAddressId, Long roomId) {
        throw new IllegalStateException("Live promotional order pricing and settlement are not configured");
    }
}
