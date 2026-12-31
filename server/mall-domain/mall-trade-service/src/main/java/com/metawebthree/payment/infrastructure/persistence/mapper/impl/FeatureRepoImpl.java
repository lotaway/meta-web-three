package com.metawebthree.payment.infrastructure.persistence.mapper.impl;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.metawebthree.common.generated.rpc.GetUserRiskProfileRequest;
import com.metawebthree.common.generated.rpc.GetUserRiskProfileResponse;
import com.metawebthree.common.generated.rpc.UserRiskProfile;
import com.metawebthree.common.generated.rpc.UserRiskProfileService;
import com.metawebthree.order.domain.model.OrderDO;
import com.metawebthree.order.infrastructure.persistence.mapper.OrderMapper;
import com.metawebthree.payment.application.dto.DecisionRequest;
import com.metawebthree.payment.infrastructure.persistence.mapper.FeatureRepo;
import org.apache.dubbo.config.annotation.DubboReference;
import org.springframework.stereotype.Repository;

import java.util.LinkedHashMap;
import java.util.Map;

@Repository
public class FeatureRepoImpl implements FeatureRepo {

    private final OrderMapper orderMapper;

    @DubboReference(check = false, lazy = true)
    private UserRiskProfileService userRiskProfileService;

    public FeatureRepoImpl(OrderMapper orderMapper) {
        this.orderMapper = orderMapper;
    }

    @Override
    public Map<String, Object> load(DecisionRequest request) {
        if (request == null || request.getUserId() == null) {
            throw new IllegalArgumentException("Risk decision requires a user ID");
        }

        GetUserRiskProfileRequest profileRequest = GetUserRiskProfileRequest.newBuilder()
                .setUserId(request.getUserId())
                .build();
        GetUserRiskProfileResponse response = userRiskProfileService.getUserRiskProfile(profileRequest);
        if (response == null || !response.hasProfile()) {
            throw new IllegalStateException("User risk profile is unavailable");
        }

        UserRiskProfile profile = response.getProfile();
        if (profile.getUserId() != request.getUserId()) {
            throw new IllegalStateException("User risk profile identity does not match the decision request");
        }

        Map<String, Object> features = new LinkedHashMap<>();
        features.put("age", profile.getAge());
        features.put("external_debt_ratio", profile.getExternalDebtRatio());
        features.put("gps_stability", profile.getGpsStability());
        features.put("device_shared_degree", profile.getDeviceSharedDegree());
        features.put("device_risk_tag", normalizeDeviceRiskTag(profile));
        features.put("first_order", hasNoOrders(request.getUserId()));
        return features;
    }

    private String normalizeDeviceRiskTag(UserRiskProfile profile) {
        return switch (profile.getDeviceRiskTag()) {
            case LOW_RISK -> "NORMAL";
            case EMU -> "EMU";
            case HIGH_RISK -> "HIGH_RISK";
            case UNKNOWN, UNRECOGNIZED -> "UNKNOWN";
        };
    }

    private boolean hasNoOrders(Long userId) {
        Long count = orderMapper.selectCount(new LambdaQueryWrapper<OrderDO>()
                .eq(OrderDO::getUserId, userId));
        return count == null || count == 0;
    }
}
