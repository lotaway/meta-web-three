package com.metawebthree.wallet.application.query;

import com.metawebthree.wallet.application.dto.WalletTransactionDTO;
import com.metawebthree.wallet.domain.repository.WalletRepository;
import com.metawebthree.wallet.domain.repository.WalletTransactionRepository;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.Map;

@Service
public class WalletTransactionQueryService {
    private final WalletRepository walletRepository;
    private final WalletTransactionRepository transactionRepository;

    public WalletTransactionQueryService(WalletRepository walletRepository,
                                         WalletTransactionRepository transactionRepository) {
        this.walletRepository = walletRepository;
        this.transactionRepository = transactionRepository;
    }

    public Map<String, Object> list(Long walletId, Integer pageNum, Integer pageSize) {
        if (walletId == null || walletId <= 0) {
            throw new IllegalArgumentException("Wallet ID must be positive");
        }
        if (pageNum == null || pageNum < 1 || pageSize == null || pageSize < 1 || pageSize > 100) {
            throw new IllegalArgumentException("Wallet transaction page number and page size are invalid");
        }
        if (walletRepository.findById(walletId).isEmpty()) {
            throw new IllegalArgumentException("Wallet not found");
        }

        long offset = (long) (pageNum - 1) * pageSize;
        List<WalletTransactionDTO> transactions = transactionRepository
            .findByWalletId(walletId, pageSize, offset)
            .stream()
            .map(WalletTransactionDTO::new)
            .toList();

        return Map.of(
            "list", transactions,
            "total", transactionRepository.countByWalletId(walletId),
            "pageNum", pageNum,
            "pageSize", pageSize
        );
    }
}