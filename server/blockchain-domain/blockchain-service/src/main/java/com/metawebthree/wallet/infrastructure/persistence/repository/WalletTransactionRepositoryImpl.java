package com.metawebthree.wallet.infrastructure.persistence.repository;

import com.metawebthree.wallet.domain.entity.WalletTransaction;
import com.metawebthree.wallet.domain.repository.WalletTransactionRepository;
import org.springframework.stereotype.Repository;

import java.util.List;

@Repository
public class WalletTransactionRepositoryImpl implements WalletTransactionRepository {
    private final WalletTransactionMapper mapper;

    public WalletTransactionRepositoryImpl(WalletTransactionMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public void save(WalletTransaction transaction) {
        mapper.insert(transaction);
    }

    @Override
    public long countByWalletId(Long walletId) {
        return mapper.countByWalletId(walletId);
    }

    @Override
    public List<WalletTransaction> findByWalletId(Long walletId, int limit, long offset) {
        return mapper.findByWalletId(walletId, limit, offset);
    }
}