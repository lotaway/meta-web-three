package com.metawebthree.wallet.application.query;

import com.metawebthree.wallet.application.dto.WalletDTO;
import com.metawebthree.wallet.domain.entity.Wallet;
import com.metawebthree.wallet.domain.repository.WalletPageResult;
import com.metawebthree.wallet.domain.repository.WalletRepository;
import com.metawebthree.wallet.domain.repository.WalletStatistics;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

@Service
public class WalletQueryService {

    private final WalletRepository walletRepository;

    public WalletQueryService(WalletRepository walletRepository) {
        this.walletRepository = walletRepository;
    }

    public WalletDTO getById(Long id, String userId) {
        Wallet wallet = walletRepository.findById(id)
            .filter(value -> userId == null || value.getUserId().equals(userId))
            .orElse(null);
        return wallet == null ? null : toDTO(wallet);
    }

    public WalletDTO getById(Long id) {
        return walletRepository.findById(id)
            .map(this::toDTO)
            .orElseThrow(() -> new IllegalArgumentException("Wallet not found"));
    }

    public WalletDTO getByUserIdAndChainType(String userId, String chainType) {
        return walletRepository.findByUserIdAndChainType(userId, chainType)
            .map(this::toDTO)
            .orElseThrow(() -> new IllegalArgumentException("Wallet not found"));
    }

    public List<WalletDTO> getByUserId(String userId) {
        return walletRepository.findByUserId(userId).stream()
            .map(this::toDTO)
            .collect(Collectors.toList());
    }

    public Map<String, Object> listWallets(Integer pageNum, Integer pageSize, String userId, String chainType, String status) {
        int currentPage = pageNum == null ? 1 : Math.max(1, pageNum);
        int currentSize = pageSize == null ? 10 : Math.min(100, Math.max(1, pageSize));
        WalletPageResult page = walletRepository.findPage(currentPage, currentSize, userId, chainType, status);
        List<WalletDTO> records = page.records().stream().map(this::toDTO).collect(Collectors.toList());
        return Map.of(
            "list", records,
            "total", page.total(),
            "pageNum", currentPage,
            "pageSize", currentSize
        );
    }

    public Map<String, Object> getStatistics() {
        WalletStatistics statistics = walletRepository.getStatistics();
        return Map.of(
            "totalCount", statistics.totalCount(),
            "activeCount", statistics.activeCount(),
            "frozenCount", statistics.frozenCount(),
            "totalBalance", statistics.totalBalance(),
            "chainTypeCount", statistics.chainTypeCount()
        );
    }

    private WalletDTO toDTO(Wallet wallet) {
        return new WalletDTO(wallet.getId(), wallet.getUserId(), wallet.getChainType(),
            wallet.getAddress(), wallet.getBalance(), wallet.getStatus());
    }
}
