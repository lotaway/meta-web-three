package com.metaweb.datasource.pipeline.repository;

import java.util.Set;
import java.util.function.BooleanSupplier;

import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Repository;
import org.springframework.transaction.support.TransactionTemplate;

@Repository
public class EventLedgerRepository {

    private static final Set<String> ALLOWED_SINK_TABLES = Set.of(
            "order_analytics",
            "inventory_analytics",
            "user_behavior_analytics");

    private final JdbcTemplate jdbcTemplate;
    private final TransactionTemplate transactionTemplate;

    public EventLedgerRepository(
            @Qualifier("eventLedgerJdbcTemplate") JdbcTemplate jdbcTemplate,
            @Qualifier("eventLedgerTransactionTemplate") TransactionTemplate transactionTemplate) {
        this.jdbcTemplate = jdbcTemplate;
        this.transactionTemplate = transactionTemplate;
    }

    public void process(String sinkTable, String eventId, String payloadHash,
            BooleanSupplier targetExists, Runnable insert) {
        if (!ALLOWED_SINK_TABLES.contains(sinkTable)) {
            throw new IllegalArgumentException("Unsupported ETL sink table");
        }
        if (eventId == null || eventId.isBlank() || payloadHash == null || !payloadHash.matches("[0-9a-f]{64}")) {
            throw new IllegalArgumentException("A valid event ID and payload fingerprint are required");
        }

        jdbcTemplate.update("""
                INSERT INTO etl_event_ledger (
                    sink_table, event_id, payload_hash, status
                ) VALUES (?, ?, ?, 'PENDING')
                ON CONFLICT (sink_table, event_id) DO NOTHING
                """, sinkTable, eventId, payloadHash);

        try {
            transactionTemplate.executeWithoutResult(transaction -> {
                var row = jdbcTemplate.queryForMap("""
                        SELECT payload_hash, status
                        FROM etl_event_ledger
                        WHERE sink_table = ? AND event_id = ?
                        FOR UPDATE
                        """, sinkTable, eventId);
                String storedHash = String.valueOf(row.get("payload_hash"));
                String status = String.valueOf(row.get("status"));
                if (!payloadHash.equals(storedHash)) {
                    throw new IllegalArgumentException("Event ID was reused with a different payload");
                }
                if ("COMPLETED".equals(status)) {
                    return;
                }
                if (targetExists.getAsBoolean()) {
                    markCompleted(sinkTable, eventId);
                    return;
                }

                jdbcTemplate.update("""
                        UPDATE etl_event_ledger
                        SET attempt_count = attempt_count + 1,
                            last_error = NULL,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE sink_table = ? AND event_id = ?
                        """, sinkTable, eventId);

                insert.run();
                markCompleted(sinkTable, eventId);
            });
        } catch (RuntimeException error) {
            jdbcTemplate.update("""
                    UPDATE etl_event_ledger
                    SET attempt_count = attempt_count + 1,
                        last_error = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE sink_table = ? AND event_id = ? AND status = 'PENDING'
                    """, errorMessage(error), sinkTable, eventId);
            throw error;
        }
    }

    private void markCompleted(String sinkTable, String eventId) {
        jdbcTemplate.update("""
                UPDATE etl_event_ledger
                SET status = 'COMPLETED',
                    last_error = NULL,
                    completed_at = CURRENT_TIMESTAMP,
                    updated_at = CURRENT_TIMESTAMP
                WHERE sink_table = ? AND event_id = ?
                """, sinkTable, eventId);
    }

    private String errorMessage(RuntimeException error) {
        String message = error.getMessage() == null ? error.getClass().getSimpleName() : error.getMessage();
        return message.substring(0, Math.min(message.length(), 2000));
    }
}
