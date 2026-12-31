package com.metawebthree.socialcommerce.domain.ports;

import java.math.BigDecimal;

public interface CommissionPort {
    boolean createReward(Long orderId, Long userId, Long fromUserId, BigDecimal amount,
            String businessKey, String sourceType);
    void cancelReward(String businessKey);
}
