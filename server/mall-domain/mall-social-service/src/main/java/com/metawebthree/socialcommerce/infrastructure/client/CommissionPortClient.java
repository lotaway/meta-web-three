package com.metawebthree.socialcommerce.infrastructure.client;

import java.math.BigDecimal;

import org.springframework.stereotype.Component;

import com.metawebthree.socialcommerce.domain.ports.CommissionPort;

@Component
public class CommissionPortClient implements CommissionPort {

    @Override
    public void settleCommission(Long userId, BigDecimal amount, String source) {
        throw new IllegalStateException("Social-commerce commission ledger integration is not configured");
    }

    @Override
    public void freezeCommission(Long userId, BigDecimal amount) {
        throw new IllegalStateException("Social-commerce commission freeze integration is not configured");
    }

    @Override
    public void unfreezeCommission(Long userId, BigDecimal amount) {
        throw new IllegalStateException("Social-commerce commission release integration is not configured");
    }
}
