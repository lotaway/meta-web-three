package com.metawebthree.wallet.application.query;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.Mockito.when;

import com.metawebthree.wallet.domain.entity.Wallet;
import com.metawebthree.wallet.domain.repository.WalletRepository;
import java.math.BigDecimal;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

@ExtendWith(MockitoExtension.class)
class WalletQueryServiceTest {

    @Mock
    private WalletRepository walletRepository;

    private WalletQueryService service;

    @BeforeEach
    void setUp() {
        service = new WalletQueryService(walletRepository);
    }

    @Test
    void listWallets_shouldFilterSortAndPaginate() {
        Wallet older = wallet(1L, "user-1", "SOLANA", "ACTIVE", LocalDateTime.parse("2026-01-01T00:00:00"));
        Wallet newer = wallet(2L, "user-2", "SOLANA", "FROZEN", LocalDateTime.parse("2026-02-01T00:00:00"));
        Wallet matchingOlder = wallet(4L, "user-4", "SOLANA", "FROZEN", LocalDateTime.parse("2026-01-15T00:00:00"));
        Wallet unrelated = wallet(3L, "user-3", "ETHEREUM", "ACTIVE", LocalDateTime.parse("2026-03-01T00:00:00"));
        when(walletRepository.findAll()).thenReturn(new ArrayList<>(List.of(older, newer, matchingOlder, unrelated)));

        var result = service.listWallets(2, 1, "user", "SOLANA", "FROZEN");

        assertEquals(2, result.get("total"));
        assertEquals(2, result.get("pageNum"));
        assertEquals(1, result.get("pageSize"));
        assertEquals(4L, ((com.metawebthree.wallet.application.dto.WalletDTO) ((List<?>) result.get("list")).get(0)).getId());
    }

    @Test
    void listWallets_shouldRejectInvalidPagination() {
        assertThrows(IllegalArgumentException.class, () -> service.listWallets(0, 10, null, null, null));
        assertThrows(IllegalArgumentException.class, () -> service.listWallets(1, 101, null, null, null));
    }

    @Test
    void adminLookup_shouldAllowCrossUserDetailsWhileUserLookupEnforcesOwnership() {
        Wallet wallet = wallet(8L, "owner", "SOLANA", "ACTIVE", LocalDateTime.now());
        when(walletRepository.findById(8L)).thenReturn(Optional.of(wallet));

        assertEquals("owner", service.getById(8L).getUserId());
        assertNull(service.getById(8L, "different-user"));
        assertEquals("owner", service.getById(8L, "owner").getUserId());
    }

    private Wallet wallet(Long id, String userId, String chainType, String status, LocalDateTime createdAt) {
        Wallet wallet = new Wallet(userId, chainType, "address-" + id);
        wallet.setId(id);
        wallet.setStatus(status);
        wallet.setBalance(new BigDecimal("100.00"));
        wallet.setCreatedAt(createdAt);
        return wallet;
    }
}
