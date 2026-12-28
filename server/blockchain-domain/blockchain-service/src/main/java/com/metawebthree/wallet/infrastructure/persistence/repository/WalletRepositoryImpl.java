package com.metawebthree.wallet.infrastructure.persistence.repository;

import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import com.metawebthree.wallet.domain.entity.Wallet;
import com.metawebthree.wallet.domain.repository.WalletPageResult;
import com.metawebthree.wallet.domain.repository.WalletRepository;
import com.metawebthree.wallet.domain.repository.WalletStatistics;
import org.springframework.dao.OptimisticLockingFailureException;
import org.springframework.stereotype.Repository;

import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.stream.Collectors;

@Repository
public class WalletRepositoryImpl implements WalletRepository {

    private final WalletMapper walletMapper;

    public WalletRepositoryImpl(WalletMapper walletMapper) {
        this.walletMapper = walletMapper;
    }

    @Override
    public Optional<Wallet> findById(Long id) {
        return Optional.ofNullable(walletMapper.selectById(id));
    }

    @Override
    public Optional<Wallet> findByUserIdAndChainType(String userId, String chainType) {
        return walletMapper.findByUserIdAndChainType(userId, chainType);
    }

    @Override
    public List<Wallet> findByUserId(String userId) {
        return walletMapper.findByUserId(userId);
    }

    @Override
    public WalletPageResult findPage(int pageNum, int pageSize, String userId, String chainType, String status) {
        Page<Wallet> page = new Page<>(pageNum, pageSize);
        walletMapper.selectPage(page, userId, chainType, status);
        return new WalletPageResult(page.getRecords(), page.getTotal());
    }

    @Override
    public WalletStatistics getStatistics() {
        Map<String, Long> chainTypeCount = walletMapper.countByChainType().stream()
            .collect(Collectors.toMap(
                row -> String.valueOf(row.get("chainType")),
                row -> ((Number) row.get("count")).longValue()
            ));
        return new WalletStatistics(
            walletMapper.countAll(),
            walletMapper.countActive(),
            walletMapper.countFrozen(),
            walletMapper.sumBalance(),
            chainTypeCount
        );
    }

    @Override
    public Wallet save(Wallet wallet) {
        if (wallet.getId() == null) {
            walletMapper.insert(wallet);
            return wallet;
        }
        if (walletMapper.updateById(wallet) != 1) {
            throw new OptimisticLockingFailureException("Wallet was modified by another request");
        }
        return wallet;
    }
}
