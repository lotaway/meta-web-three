package com.metawebthree.socialcommerce.infrastructure.client;

import java.math.BigDecimal;

import org.apache.dubbo.config.annotation.DubboReference;
import org.springframework.stereotype.Component;

import com.metawebthree.common.generated.rpc.CancelDirectRewardRequest;
import com.metawebthree.common.generated.rpc.CancelDirectRewardResponse;
import com.metawebthree.common.generated.rpc.CommissionService;
import com.metawebthree.common.generated.rpc.DirectRewardRequest;
import com.metawebthree.common.generated.rpc.DirectRewardResponse;
import com.metawebthree.socialcommerce.domain.ports.CommissionPort;

@Component
public class CommissionPortClient implements CommissionPort {

    @DubboReference(check = false, lazy = true)
    private CommissionService commissionService;

    @Override
    public boolean createReward(Long orderId, Long userId, Long fromUserId, BigDecimal amount,
            String businessKey, String sourceType) {
        DirectRewardResponse response = commissionService.createDirectReward(DirectRewardRequest.newBuilder()
                .setOrderId(orderId)
                .setUserId(userId)
                .setFromUserId(fromUserId)
                .setAmount(amount.toPlainString())
                .setBusinessKey(businessKey)
                .setSourceType(sourceType)
                .build());
        if (!response.getSuccess()) {
            throw new IllegalStateException("Commission reward creation failed: " + response.getMessage());
        }
        return response.getDuplicated();
    }

    @Override
    public void cancelReward(String businessKey) {
        CancelDirectRewardResponse response = commissionService.cancelDirectReward(
                CancelDirectRewardRequest.newBuilder().setBusinessKey(businessKey).build());
        if (!response.getSuccess()) {
            throw new IllegalStateException("Commission reward cancellation failed: " + response.getMessage());
        }
    }
}
