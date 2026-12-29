package com.metawebthree.wallet.application.command;

import com.metawebthree.wallet.application.dto.WalletDTO;
import com.metawebthree.wallet.domain.entity.Wallet;
import com.metawebthree.wallet.domain.entity.WalletTransaction;
import com.metawebthree.wallet.domain.repository.WalletRepository;
import com.metawebthree.wallet.domain.repository.WalletTransactionRepository;
import com.metawebthree.wallet.domain.service.WalletDomainService;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.math.BigDecimal;

@Service
public class WalletCommandService {
    private final WalletRepository walletRepository;
    private final WalletTransactionRepository transactionRepository;
    private final WalletDomainService walletDomainService;

    public WalletCommandService(WalletRepository walletRepository,
                                WalletTransactionRepository transactionRepository,
                                WalletDomainService walletDomainService) {
        this.walletRepository = walletRepository;
        this.transactionRepository = transactionRepository;
        this.walletDomainService = walletDomainService;
    }

    @Transactional
    public WalletDTO createWallet(String userId, String chainType, String address) {
        walletRepository.findByUserIdAndChainType(userId, chainType)
            .ifPresent(w -> { throw new IllegalStateException("Wallet already exists for this chain"); });

        Wallet wallet = walletDomainService.createWallet(userId, chainType, address);
        Wallet saved = walletRepository.save(wallet);
        return toDTO(saved);
    }

    @Transactional
    public WalletDTO deposit(Long walletId, BigDecimal amount, String userId) {
        return changeBalance(walletId, amount, userId, userId, "DEPOSIT", true);
    }

    @Transactional
    public WalletDTO withdraw(Long walletId, BigDecimal amount, String userId) {
        return changeBalance(walletId, amount, userId, userId, "WITHDRAW", false);
    }

    @Transactional
    public WalletDTO depositAsAdmin(Long walletId, BigDecimal amount, String operatorId) {
        Wallet wallet = findForUpdate(walletId);
        return applyBalanceChange(wallet, amount, operatorId, "DEPOSIT", true);
    }

    @Transactional
    public WalletDTO withdrawAsAdmin(Long walletId, BigDecimal amount, String operatorId) {
        Wallet wallet = findForUpdate(walletId);
        return applyBalanceChange(wallet, amount, operatorId, "WITHDRAW", false);
    }

    @Transactional
    public WalletDTO freeze(Long walletId) {
        Wallet wallet = findForUpdate(walletId);
        walletDomainService.freeze(wallet);
        return toDTO(walletRepository.save(wallet));
    }

    @Transactional
    public WalletDTO unfreeze(Long walletId) {
        Wallet wallet = findForUpdate(walletId);
        walletDomainService.unfreeze(wallet);
        return toDTO(walletRepository.save(wallet));
    }

    private WalletDTO changeBalance(Long walletId, BigDecimal amount, String userId,
                                    String operatorId, String type, boolean deposit) {
        Wallet wallet = findForUpdate(walletId);
        if (deposit) {
            walletDomainService.deposit(wallet, amount, userId);
        } else {
            walletDomainService.withdraw(wallet, amount, userId);
        }
        return saveBalanceChange(wallet, amount, operatorId, type);
    }

    private WalletDTO applyBalanceChange(Wallet wallet, BigDecimal amount, String operatorId,
                                         String type, boolean deposit) {
        if (deposit) {
            walletDomainService.deposit(wallet, amount, wallet.getUserId());
        } else {
            walletDomainService.withdraw(wallet, amount, wallet.getUserId());
        }
        return saveBalanceChange(wallet, amount, operatorId, type);
    }

    private WalletDTO saveBalanceChange(Wallet wallet, BigDecimal amount, String operatorId, String type) {
        BigDecimal balanceAfter = wallet.getBalance();
        BigDecimal balanceBefore = "DEPOSIT".equals(type)
            ? balanceAfter.subtract(amount)
            : balanceAfter.add(amount);
        Wallet saved = walletRepository.save(wallet);
        transactionRepository.save(new WalletTransaction(
            saved.getId(), saved.getUserId(), operatorId, type, amount, balanceBefore, balanceAfter
        ));
        return toDTO(saved);
    }

    private Wallet findForUpdate(Long walletId) {
        return walletRepository.findByIdForUpdate(walletId)
            .orElseThrow(() -> new IllegalArgumentException("Wallet not found"));
    }

    private WalletDTO toDTO(Wallet wallet) {
        return new WalletDTO(wallet.getId(), wallet.getUserId(), wallet.getChainType(),
            wallet.getAddress(), wallet.getBalance(), wallet.getStatus());
    }
}