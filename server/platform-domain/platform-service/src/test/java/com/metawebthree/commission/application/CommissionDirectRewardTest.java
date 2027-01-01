package com.metawebthree.commission.application;

import java.math.BigDecimal;
import java.time.LocalDateTime;
import java.util.List;

import com.metawebthree.commission.domain.CommissionAccount;
import com.metawebthree.commission.domain.CommissionConfig;
import com.metawebthree.commission.domain.CommissionRecord;
import com.metawebthree.commission.domain.ports.CommissionAccountStore;
import com.metawebthree.commission.domain.ports.CommissionRecordStore;
import com.metawebthree.commission.domain.ports.CommissionRelationStore;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class CommissionDirectRewardTest {

    private final LocalDateTime now = LocalDateTime.of(2026, 12, 31, 10, 0);
    private CommissionRecordStore recordStore;
    private CommissionAccountStore accountStore;
    private CommissionCommandService service;

    @BeforeEach
    void setUp() {
        recordStore = mock(CommissionRecordStore.class);
        accountStore = mock(CommissionAccountStore.class);
        CommissionRelationStore relationStore = mock(CommissionRelationStore.class);
        CommissionConfigProvider configProvider = mock(CommissionConfigProvider.class);
        TimeProvider timeProvider = () -> now;
        when(configProvider.getConfig()).thenReturn(new CommissionConfig(
                new BigDecimal("0.10"), List.of(new BigDecimal("0.10")), 1, 30));
        service = new CommissionCommandService(
                relationStore, recordStore, accountStore, configProvider, timeProvider);
    }

    private CommissionAccount account() {
        CommissionAccount account = new CommissionAccount();
        account.setId(10L);
        account.setUserId(20L);
        account.setTotalAmount(new BigDecimal("5.00"));
        account.setAvailableAmount(new BigDecimal("2.00"));
        account.setFrozenAmount(new BigDecimal("3.00"));
        return account;
    }

    private CommissionRecord reward() {
        CommissionRecord record = new CommissionRecord();
        record.setId(30L);
        record.setOrderId(40L);
        record.setUserId(20L);
        record.setFromUserId(50L);
        record.setLevel(0);
        record.setBusinessKey("SHARE_REWARD:60:40");
        record.setSourceType("SHARE_REWARD");
        record.setAmount(new BigDecimal("1.25"));
        record.setStatus("PENDING");
        record.setAvailableAt(now.plusDays(30));
        return record;
    }

    @Test
    void createsFrozenRewardWithStableBusinessKeyAndConfiguredHoldWindow() {
        when(recordStore.findByBusinessKey("SHARE_REWARD:60:40")).thenReturn(null);
        when(accountStore.findByUserId(20L)).thenReturn(account());

        boolean duplicated = service.createDirectReward(
                40L, 20L, 50L, new BigDecimal("1.25"), "SHARE_REWARD:60:40", "SHARE_REWARD");

        assertFalse(duplicated);
        ArgumentCaptor<CommissionRecord> captor = ArgumentCaptor.forClass(CommissionRecord.class);
        verify(recordStore).save(captor.capture());
        assertEquals(now.plusDays(30), captor.getValue().getAvailableAt());
        assertEquals("SHARE_REWARD", captor.getValue().getSourceType());
        verify(accountStore).updateBalances(eq(10L), any(CommissionAccount.class), eq(now));
    }

    @Test
    void identicalBusinessKeyRetryDoesNotCreateOrFreezeAgain() {
        when(recordStore.findByBusinessKey("SHARE_REWARD:60:40")).thenReturn(reward());

        boolean duplicated = service.createDirectReward(
                40L, 20L, 50L, new BigDecimal("1.25"), "SHARE_REWARD:60:40", "SHARE_REWARD");

        assertTrue(duplicated);
        verify(recordStore, never()).save(any());
        verify(accountStore, never()).updateBalances(any(), any(), any());
    }

    @Test
    void conflictingBusinessKeyIsRejected() {
        when(recordStore.findByBusinessKey("SHARE_REWARD:60:40")).thenReturn(reward());

        assertThrows(IllegalStateException.class, () -> service.createDirectReward(
                40L, 20L, 50L, new BigDecimal("2.00"), "SHARE_REWARD:60:40", "SHARE_REWARD"));
    }

    @Test
    void cancellationMovesFrozenBalanceBackExactlyOnce() {
        when(recordStore.findByBusinessKey("SHARE_REWARD:60:40")).thenReturn(reward());
        when(recordStore.updateStatus(30L, "PENDING", "CANCELED", now)).thenReturn(true);
        when(accountStore.findByUserId(20L)).thenReturn(account());

        boolean duplicated = service.cancelDirectReward("SHARE_REWARD:60:40");

        assertFalse(duplicated);
        verify(accountStore).updateBalances(eq(10L), any(CommissionAccount.class), eq(now));
    }

    @Test
    void repeatedCancellationDoesNotChangeAccountAgain() {
        CommissionRecord cancelled = reward();
        cancelled.setStatus("CANCELED");
        when(recordStore.findByBusinessKey("SHARE_REWARD:60:40")).thenReturn(cancelled);

        boolean duplicated = service.cancelDirectReward("SHARE_REWARD:60:40");

        assertTrue(duplicated);
        verify(recordStore, never()).updateStatus(any(), any(), any(), any());
        verify(accountStore, never()).updateBalances(any(), any(), any());
    }
}
