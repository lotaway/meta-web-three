package com.metawebthree.groupbuying.infrastructure.client;

import java.math.BigDecimal;

import org.springframework.stereotype.Component;

import com.metawebthree.groupbuying.domain.ports.OrderPort;

@Component
public class OrderPortClient implements OrderPort {

    @Override
    public Long createOrder(Long userId, Long productId, Integer quantity, BigDecimal amount, String remark) {
        throw new IllegalStateException("Group-buy order integration is not configured");
    }

    @Override
    public void cancelOrder(Long orderId) {
        throw new IllegalStateException("Group-buy order cancellation integration is not configured");
    }

    @Override
    public void payOrder(Long orderId) {
        throw new IllegalStateException("Group-buy order payment integration is not configured");
    }
}
