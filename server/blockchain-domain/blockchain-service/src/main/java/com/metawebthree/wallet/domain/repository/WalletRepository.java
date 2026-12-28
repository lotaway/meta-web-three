package com.metawebthree.wallet.domain.repository;

import com.metawebthree.wallet.domain.entity.Wallet;
import java.math.BigDecimal;
import java.util.List;
import java.util.Map;
import java.util.Optional;

public interface WalletRepository {
    Optional<Wallet> findById(Long id);
    Optional<Wallet> findByUserIdAndChainType(String userId, String chainType);
    List<Wallet> findByUserId(String userId);
    WalletPageResult findPage(int pageNum, int pageSize, String userId, String chainType, String status);
    WalletStatistics getStatistics();
    Wallet save(Wallet wallet);
}
