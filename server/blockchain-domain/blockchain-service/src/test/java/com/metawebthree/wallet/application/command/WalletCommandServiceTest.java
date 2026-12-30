package com.metawebthree.wallet.application.command;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.when;

import com.metawebthree.wallet.domain.entity.Wallet;
import com.metawebthree.wallet.domain.entity.WalletTransaction;
import com.metawebthree.wallet.domain.repository.WalletRepository;
import com.metawebthree.wallet.domain.repository.WalletTransactionRepository;
import com.metawebthree.wallet.domain.service.WalletDomainService;
import java.math.BigDecimal;
import java.util.Optional;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

@ExtendWith(MockitoExtension.class)
class WalletCommandServiceTest {

    @Mock
    private WalletRepository walletRepository;

    @Mock
    private WalletTransactionRepository transactionRepository;

    @Mock
    private WalletDomainService walletDomainService;

    private WalletCommandService service;

    @BeforeEach
    void setUp() {
        service = new WalletCommandService(walletRepository, transactionRepository, walletDomainService);
    }

    @Test
    void createWallet_shouldPersistNewWallet() {
        Wallet wallet = new Wallet("user-1", "SOLANA", "wallet-address");
        when(walletDomainService.createWallet("user-1", "SOLANA", "wallet-address")).thenReturn(wallet);
        when(walletRepository.save(wallet)).thenReturn(wallet);

        var result = service.createWallet("user-1", "SOLANA", "wallet-address");

        assertEquals("user-1", result.getUserId());
        verify(walletRepository).save(wallet);
    }

    @Test
    void createWallet_shouldRejectDuplicateUserAndChain() {
        Wallet existing = new Wallet("user-1", "SOLANA", "existing-address");
        when(walletRepository.findByUserIdAndChainType("user-1", "SOLANA")).thenReturn(Optional.of(existing));

        assertThrows(IllegalStateException.class, () -> service.createWallet("user-1", "SOLANA", "new-address"));
        verify(walletRepository, never()).save(any(Wallet.class));
    }

    @Test
    void adminDepositAndWithdraw_shouldPersistBalancesAndLedgerEntries() {
        Wallet wallet = new Wallet("user-1", "SOLANA", "wallet-address");
        wallet.setId(12L);
        when(walletRepository.findByIdForUpdate(12L)).thenReturn(Optional.of(wallet));
        when(walletRepository.save(any(Wallet.class))).thenAnswer(invocation -> invocation.getArgument(0));
        doAnswer(invocation -> {
            ((Wallet) invocation.getArgument(0)).deposit(invocation.getArgument(1));
            return null;
        }).when(walletDomainService).deposit(any(Wallet.class), any(BigDecimal.class), any(String.class));
        doAnswer(invocation -> {
            ((Wallet) invocation.getArgument(0)).withdraw(invocation.getArgument(1));
            return null;
        }).when(walletDomainService).withdraw(any(Wallet.class), any(BigDecimal.class), any(String.class));

        service.depositAsAdmin(12L, new BigDecimal("50.00"), "admin-1");
        service.withdrawAsAdmin(12L, new BigDecimal("20.00"), "admin-1");

        assertEquals(new BigDecimal("30.00"), wallet.getBalance());
        ArgumentCaptor<WalletTransaction> transactions = ArgumentCaptor.forClass(WalletTransaction.class);
        verify(transactionRepository, org.mockito.Mockito.times(2)).save(transactions.capture());
        assertEquals("DEPOSIT", transactions.getAllValues().get(0).getType());
        assertEquals(new BigDecimal("0.00"), transactions.getAllValues().get(0).getBalanceBefore());
        assertEquals(new BigDecimal("50.00"), transactions.getAllValues().get(0).getBalanceAfter());
        assertEquals("WITHDRAW", transactions.getAllValues().get(1).getType());
        assertEquals(new BigDecimal("50.00"), transactions.getAllValues().get(1).getBalanceBefore());
        assertEquals(new BigDecimal("30.00"), transactions.getAllValues().get(1).getBalanceAfter());
    }

    @Test
    void freezeAndUnfreeze_shouldPersistStateTransitions() {
        Wallet wallet = new Wallet("user-1", "SOLANA", "wallet-address");
        wallet.setId(12L);
        when(walletRepository.findByIdForUpdate(12L)).thenReturn(Optional.of(wallet));
        when(walletRepository.save(any(Wallet.class))).thenAnswer(invocation -> invocation.getArgument(0));
        doAnswer(invocation -> {
            ((Wallet) invocation.getArgument(0)).freeze();
            return null;
        }).when(walletDomainService).freeze(wallet);
        doAnswer(invocation -> {
            ((Wallet) invocation.getArgument(0)).unfreeze();
            return null;
        }).when(walletDomainService).unfreeze(wallet);

        assertEquals("FROZEN", service.freeze(12L).getStatus());
        assertEquals("ACTIVE", service.unfreeze(12L).getStatus());
        verify(walletRepository, org.mockito.Mockito.times(2)).save(wallet);
    }
}
