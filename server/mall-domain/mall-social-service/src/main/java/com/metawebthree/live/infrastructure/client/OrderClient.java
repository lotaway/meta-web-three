package com.metawebthree.live.infrastructure.client;

import com.metawebthree.live.domain.ports.OrderPort;
import org.springframework.stereotype.Component;

@Component
public class OrderClient implements OrderPort {

    @Override
    public Long createOrder(Long userId, Long productId, Integer quantity, Long roomId) {
        throw new IllegalStateException("Live order integration is not configured");
    }
}
