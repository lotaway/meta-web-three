package com.metaweb.datasource.pipeline.repository;

import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;

import org.junit.jupiter.api.Test;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.transaction.TransactionStatus;
import org.springframework.transaction.support.TransactionTemplate;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.contains;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class EventLedgerRepositoryTest {

    private static final String EVENT_ID = "event-1";
    private static final String PAYLOAD_HASH = "a".repeat(64);

    @Test
    void writesTargetAndMarksLedgerCompletedWithinTheTransaction() {
        JdbcTemplate jdbcTemplate = mock(JdbcTemplate.class);
        TransactionTemplate transactionTemplate = transactionTemplate();
        when(jdbcTemplate.queryForMap(anyString(), any(Object[].class))).thenReturn(
                Map.of("payload_hash", PAYLOAD_HASH, "status", "PENDING"));

        AtomicBoolean inserted = new AtomicBoolean();
        EventLedgerRepository repository = new EventLedgerRepository(jdbcTemplate, transactionTemplate);

        repository.process("order_analytics", EVENT_ID, PAYLOAD_HASH, () -> false,
                () -> inserted.set(true));

        verify(jdbcTemplate).update(contains("SET status = 'COMPLETED'"), eq("order_analytics"), eq(EVENT_ID));
        verify(jdbcTemplate).queryForMap(contains("FOR UPDATE"), eq("order_analytics"), eq(EVENT_ID));
        org.junit.jupiter.api.Assertions.assertTrue(inserted.get());
    }

    @Test
    void marksPendingLedgerCompletedWhenClickHouseAlreadyContainsTheEvent() {
        JdbcTemplate jdbcTemplate = mock(JdbcTemplate.class);
        TransactionTemplate transactionTemplate = transactionTemplate();
        when(jdbcTemplate.queryForMap(anyString(), any(Object[].class))).thenReturn(
                Map.of("payload_hash", PAYLOAD_HASH, "status", "PENDING"));

        AtomicBoolean inserted = new AtomicBoolean();
        EventLedgerRepository repository = new EventLedgerRepository(jdbcTemplate, transactionTemplate);

        repository.process("order_analytics", EVENT_ID, PAYLOAD_HASH, () -> true,
                () -> inserted.set(true));

        verify(jdbcTemplate).update(contains("SET status = 'COMPLETED'"), eq("order_analytics"), eq(EVENT_ID));
        org.junit.jupiter.api.Assertions.assertFalse(inserted.get());
    }

    @Test
    void rejectsAnEventIdReusedWithDifferentPayload() {
        JdbcTemplate jdbcTemplate = mock(JdbcTemplate.class);
        TransactionTemplate transactionTemplate = transactionTemplate();
        when(jdbcTemplate.queryForMap(anyString(), any(Object[].class))).thenReturn(
                Map.of("payload_hash", "b".repeat(64), "status", "PENDING"));

        EventLedgerRepository repository = new EventLedgerRepository(jdbcTemplate, transactionTemplate);

        assertThrows(IllegalArgumentException.class, () -> repository.process(
                "order_analytics", EVENT_ID, PAYLOAD_HASH, () -> false, () -> {
                    throw new AssertionError();
                }));

        verify(jdbcTemplate).update(contains("last_error = ?"),
                contains("different payload"), eq("order_analytics"), eq(EVENT_ID));
    }

    @Test
    void skipsClickHouseInsertWhenLedgerIsAlreadyCompleted() {
        JdbcTemplate jdbcTemplate = mock(JdbcTemplate.class);
        TransactionTemplate transactionTemplate = transactionTemplate();
        when(jdbcTemplate.queryForMap(anyString(), any(Object[].class))).thenReturn(
                Map.of("payload_hash", PAYLOAD_HASH, "status", "COMPLETED"));

        AtomicBoolean targetChecked = new AtomicBoolean();
        AtomicBoolean inserted = new AtomicBoolean();
        EventLedgerRepository repository = new EventLedgerRepository(jdbcTemplate, transactionTemplate);

        repository.process("order_analytics", EVENT_ID, PAYLOAD_HASH,
                () -> {
                    targetChecked.set(true);
                    return false;
                }, () -> inserted.set(true));

        org.junit.jupiter.api.Assertions.assertFalse(targetChecked.get());
        org.junit.jupiter.api.Assertions.assertFalse(inserted.get());
        verify(jdbcTemplate, never()).update(contains("SET status = 'COMPLETED'"),
                eq("order_analytics"), eq(EVENT_ID));
    }

    private TransactionTemplate transactionTemplate() {
        TransactionTemplate transactionTemplate = mock(TransactionTemplate.class);
        doAnswer(invocation -> {
            Consumer<TransactionStatus> callback = invocation.getArgument(0);
            callback.accept(null);
            return null;
        }).when(transactionTemplate).executeWithoutResult(any());
        return transactionTemplate;
    }
}
