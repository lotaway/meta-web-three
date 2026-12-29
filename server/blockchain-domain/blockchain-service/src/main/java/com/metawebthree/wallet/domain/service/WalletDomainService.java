package com.metawebthree.wallet.domain.service;

import com.metawebthree.wallet.domain.entity.Wallet;
import java.math.BigDecimal;

public interface WalletDomainService {
    Wallet createWallet(String userId, String chainType, String address);
    void deposit(Wallet wallet, BigDecimal amount, String userId);
    void withdraw(Wallet wallet, BigDecimal amount, String userId);
    void freeze(Wallet wallet);
    void unfreeze(Wallet wallet);
    boolean hasEnoughBalance(Wallet wallet, BigDecimal amount);
}