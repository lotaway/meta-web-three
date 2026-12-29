package com.metawebthree.wallet.application.dto;

import com.metawebthree.wallet.domain.entity.WalletTransaction;

import java.math.BigDecimal;
import java.time.LocalDateTime;

public class WalletTransactionDTO {
    private Long id;
    private Long walletId;
    private String userId;
    private String operatorId;
    private String type;
    private BigDecimal amount;
    private BigDecimal balanceBefore;
    private BigDecimal balanceAfter;
    private LocalDateTime createdAt;

    public WalletTransactionDTO(WalletTransaction transaction) {
        this.id = transaction.getId();
        this.walletId = transaction.getWalletId();
        this.userId = transaction.getUserId();
        this.operatorId = transaction.getOperatorId();
        this.type = transaction.getType();
        this.amount = transaction.getAmount();
        this.balanceBefore = transaction.getBalanceBefore();
        this.balanceAfter = transaction.getBalanceAfter();
        this.createdAt = transaction.getCreatedAt();
    }

    public Long getId() { return id; }
    public Long getWalletId() { return walletId; }
    public String getUserId() { return userId; }
    public String getOperatorId() { return operatorId; }
    public String getType() { return type; }
    public BigDecimal getAmount() { return amount; }
    public BigDecimal getBalanceBefore() { return balanceBefore; }
    public BigDecimal getBalanceAfter() { return balanceAfter; }
    public LocalDateTime getCreatedAt() { return createdAt; }
}