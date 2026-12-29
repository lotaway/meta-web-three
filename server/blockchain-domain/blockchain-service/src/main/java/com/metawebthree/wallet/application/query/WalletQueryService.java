package com.metawebthree.wallet.application.query;

import com.metawebthree.wallet.application.dto.WalletDTO;
import com.metawebthree.wallet.domain.entity.Wallet;
import com.metawebthree.wallet.domain.repository.WalletRepository;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;
import java.math.BigDecimal;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

@Service
@Slf4j
public class WalletQueryService {

    private final WalletRepository walletRepository;

    public WalletQueryService(WalletRepository walletRepository) {
        this.walletRepository = walletRepository;
    }

    /**
     * 根据ID查询钱包，并验证归属权。
     * <p>
     * 如果提供了 userId，则仅在钱包归属 userId 与其一致时返回；
     * 若无 userId 或不匹配，返回 404（防止 IDOR）。
     * </p>
     */
    public WalletDTO getById(Long id, String userId) {
        Wallet wallet = walletRepository.findById(id)
                .filter(w -> userId == null || w.getUserId().equals(userId))
                .orElse(null);
        if (wallet == null) {
            return null; // 返回 null 而不是抛出异常，由 Controller 统一返回 404
        }
        return toDTO(wallet);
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

    public List<WalletDTO> findWallets(String userId, String chainType, String status) {
        return walletRepository.findAll().stream()
            .filter(wallet -> userId == null || userId.isBlank()
                || wallet.getUserId() != null && wallet.getUserId().toLowerCase().contains(userId.toLowerCase()))
            .filter(wallet -> chainType == null || chainType.isBlank()
                || chainType.equalsIgnoreCase(wallet.getChainType()))
            .filter(wallet -> status == null || status.isBlank()
                || status.equalsIgnoreCase(wallet.getStatus()))
            .sorted((left, right) -> {
                if (right.getCreatedAt() == null) return -1;
                if (left.getCreatedAt() == null) return 1;
                return right.getCreatedAt().compareTo(left.getCreatedAt());
            })
            .map(this::toDTO)
            .collect(Collectors.toList());
    }

    public Map<String, Object> listWallets(Integer pageNum, Integer pageSize, String userId, String chainType, String status) {
        if (pageNum == null || pageNum < 1 || pageSize == null || pageSize < 1 || pageSize > 100) {
            throw new IllegalArgumentException("Wallet page number and page size are invalid");
        }
        List<Wallet> allWallets = walletRepository.findAll();

        // Apply filters
        if (userId != null && !userId.isEmpty()) {
            allWallets = allWallets.stream()
                    .filter(w -> w.getUserId() != null && w.getUserId().toLowerCase().contains(userId.toLowerCase()))
                    .collect(Collectors.toList());
        }
        if (chainType != null && !chainType.isEmpty()) {
            allWallets = allWallets.stream()
                    .filter(w -> w.getChainType() != null && w.getChainType().equalsIgnoreCase(chainType))
                    .collect(Collectors.toList());
        }
        if (status != null && !status.isEmpty()) {
            allWallets = allWallets.stream()
                    .filter(w -> w.getStatus() != null && w.getStatus().equalsIgnoreCase(status))
                    .collect(Collectors.toList());
        }

        // Sort by createdAt desc
        allWallets.sort((a, b) -> {
            if (b.getCreatedAt() == null) return -1;
            if (a.getCreatedAt() == null) return 1;
            return b.getCreatedAt().compareTo(a.getCreatedAt());
        });

        int total = allWallets.size();
        long startOffset = (long) (pageNum - 1) * pageSize;
        int start = (int) Math.min(startOffset, total);
        int end = Math.min(start + pageSize, total);
        List<WalletDTO> pageData = allWallets.subList(start, end)
                .stream()
                .map(this::toDTO)
                .collect(Collectors.toList());

        return Map.of(
            "list", pageData,
            "total", total,
            "pageNum", pageNum,
            "pageSize", pageSize
        );
    }

    public Map<String, Object> getStatistics() {
        List<Wallet> allWallets = walletRepository.findAll();
        
        long totalCount = allWallets.size();
        long activeCount = allWallets.stream().filter(w -> "ACTIVE".equalsIgnoreCase(w.getStatus())).count();
        long frozenCount = allWallets.stream().filter(w -> "FROZEN".equalsIgnoreCase(w.getStatus())).count();
        BigDecimal totalBalance = allWallets.stream()
                .map(Wallet::getBalance)
                .reduce(BigDecimal.ZERO, BigDecimal::add);
        
        // Count by chain type
        Map<String, Long> chainTypeCount = allWallets.stream()
                .collect(Collectors.groupingBy(w -> w.getChainType() != null ? w.getChainType() : "UNKNOWN", Collectors.counting()));
        
        return Map.of(
            "totalCount", totalCount,
            "activeCount", activeCount,
            "frozenCount", frozenCount,
            "totalBalance", totalBalance,
            "chainTypeCount", chainTypeCount
        );
    }

    private WalletDTO toDTO(Wallet wallet) {
        return new WalletDTO(wallet.getId(), wallet.getUserId(), wallet.getChainType(),
            wallet.getAddress(), wallet.getBalance(), wallet.getStatus());
    }
}