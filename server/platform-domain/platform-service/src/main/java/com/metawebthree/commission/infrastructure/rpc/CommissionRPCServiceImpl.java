package com.metawebthree.commission.infrastructure.rpc;

import java.math.BigDecimal;
import java.time.Instant;
import java.time.LocalDateTime;
import java.time.ZoneId;

import org.apache.dubbo.config.annotation.DubboService;

import com.metawebthree.commission.application.CommissionCommandService;
import com.metawebthree.common.generated.rpc.BindRequest;
import com.metawebthree.common.generated.rpc.BindResponse;
import com.metawebthree.common.generated.rpc.CalculateRequest;
import com.metawebthree.common.generated.rpc.CalculateResponse;
import com.metawebthree.common.generated.rpc.CancelRequest;
import com.metawebthree.common.generated.rpc.CancelResponse;
import com.metawebthree.common.generated.rpc.CommissionService;
import com.metawebthree.common.generated.rpc.DirectRewardRequest;
import com.metawebthree.common.generated.rpc.DirectRewardResponse;
import com.metawebthree.common.generated.rpc.CancelDirectRewardRequest;
import com.metawebthree.common.generated.rpc.CancelDirectRewardResponse;

import java.util.concurrent.CompletableFuture;

@DubboService
public class CommissionRPCServiceImpl implements CommissionService {
    private final CommissionCommandService commandService;

    public CommissionRPCServiceImpl(CommissionCommandService commandService) {
        this.commandService = commandService;
    }

    @Override
    public CalculateResponse calculate(CalculateRequest request) {
        BigDecimal payAmount = new BigDecimal(request.getPayAmount());
        LocalDateTime availableAt = LocalDateTime.ofInstant(
                Instant.ofEpochMilli(request.getAvailableAt()), ZoneId.systemDefault());
        
        commandService.calculateForOrder(request.getOrderId(), request.getUserId(), payAmount, availableAt);
        
        return CalculateResponse.newBuilder().setSuccess(true).build();
    }

    @Override
    public CompletableFuture<CalculateResponse> calculateAsync(CalculateRequest request) {
        return CompletableFuture.completedFuture(calculate(request));
    }

    @Override
    public CancelResponse cancel(CancelRequest request) {
        commandService.cancelByOrderId(request.getOrderId());
        return CancelResponse.newBuilder().setSuccess(true).build();
    }

    @Override
    public CompletableFuture<CancelResponse> cancelAsync(CancelRequest request) {
        return CompletableFuture.completedFuture(cancel(request));
    }

    @Override
    public BindResponse bind(BindRequest request) {
        commandService.bindRelation(request.getUserId(), request.getParentUserId());
        return BindResponse.newBuilder().setSuccess(true).build();
    }

    @Override
    public CompletableFuture<BindResponse> bindAsync(BindRequest request) {
        return CompletableFuture.completedFuture(bind(request));
    }

    @Override
    public DirectRewardResponse createDirectReward(DirectRewardRequest request) {
        try {
            LocalDateTime availableAt = LocalDateTime.ofInstant(
                    Instant.ofEpochMilli(request.getAvailableAt()), ZoneId.systemDefault());
            boolean duplicated = commandService.createDirectReward(
                    request.getOrderId(),
                    request.getUserId(),
                    request.getFromUserId(),
                    new BigDecimal(request.getAmount()),
                    request.getBusinessKey(),
                    request.getSourceType(),
                    availableAt);
            return DirectRewardResponse.newBuilder()
                    .setSuccess(true)
                    .setDuplicated(duplicated)
                    .setMessage(duplicated ? "Reward already recorded" : "Reward recorded")
                    .build();
        } catch (RuntimeException error) {
            return DirectRewardResponse.newBuilder()
                    .setSuccess(false)
                    .setMessage(error.getMessage() == null ? "Direct reward failed" : error.getMessage())
                    .build();
        }
    }

    @Override
    public CompletableFuture<DirectRewardResponse> createDirectRewardAsync(DirectRewardRequest request) {
        return CompletableFuture.completedFuture(createDirectReward(request));
    }

    @Override
    public CancelDirectRewardResponse cancelDirectReward(CancelDirectRewardRequest request) {
        try {
            boolean duplicated = commandService.cancelDirectReward(request.getBusinessKey());
            return CancelDirectRewardResponse.newBuilder()
                    .setSuccess(true)
                    .setDuplicated(duplicated)
                    .setMessage(duplicated ? "Reward already cancelled" : "Reward cancelled")
                    .build();
        } catch (RuntimeException error) {
            return CancelDirectRewardResponse.newBuilder()
                    .setSuccess(false)
                    .setMessage(error.getMessage() == null ? "Direct reward cancellation failed" : error.getMessage())
                    .build();
        }
    }

    @Override
    public CompletableFuture<CancelDirectRewardResponse> cancelDirectRewardAsync(CancelDirectRewardRequest request) {
        return CompletableFuture.completedFuture(cancelDirectReward(request));
    }
}
