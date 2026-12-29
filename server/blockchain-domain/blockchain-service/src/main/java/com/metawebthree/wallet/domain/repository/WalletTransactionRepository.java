package com.metawebthree.wallet.domain.repository;

import com.metawebthree.wallet.domain.entity.WalletTransaction;

import java.util.List;

public interface WalletTransactionRepository {
    void save(WalletTransaction transaction);
    long countByWalletId(Long walletId);
    List<WalletTransaction> findByWalletId(Long walletId, int limit, long offset);
}