package com.metawebthree.order.infrastructure.outbox;

import com.metawebthree.order.domain.model.OutboxEventDO;
import com.metawebthree.order.infrastructure.persistence.mapper.OutboxEventMapper;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

import java.time.LocalDateTime;
import java.util.List;
import java.util.concurrent.TimeUnit;

@Slf4j
@Component
public class OutboxEventRelay {

    private final OutboxEventMapper outboxEventMapper;
    private final KafkaTemplate<String, String> kafkaTemplate;

    @Value("${event.outbox.batch-size:100}")
    private int batchSize;

    @Value("${event.outbox.max-attempts:10}")
    private int maxAttempts;

    @Value("${event.outbox.retry-backoff-seconds:30}")
    private long retryBackoffSeconds;

    @Value("${event.outbox.send-timeout-seconds:10}")
    private long sendTimeoutSeconds;

    @Value("${event.outbox.sending-lease-seconds:60}")
    private long sendingLeaseSeconds;

    public OutboxEventRelay(OutboxEventMapper outboxEventMapper,
                            KafkaTemplate<String, String> kafkaTemplate) {
        this.outboxEventMapper = outboxEventMapper;
        this.kafkaTemplate = kafkaTemplate;
    }

    @Scheduled(fixedDelayString = "${event.outbox.poll-interval-ms:5000}")
    public void relayPendingEvents() {
        LocalDateTime now = LocalDateTime.now();
        LocalDateTime staleBefore = now.minusSeconds(sendingLeaseSeconds);
        List<OutboxEventDO> pending = outboxEventMapper.findPending(now, staleBefore, batchSize);
        for (OutboxEventDO event : pending) {
            try {
                deliver(event);
            } catch (Exception error) {
                log.error("Unexpected failure while delivering order outbox event: eventId={}",
                    event.getEventId(), error);
            }
        }
    }

    private void deliver(OutboxEventDO event) {
        if (!claim(event)) return;
        try {
            publish(event);
            markSent(event);
        } catch (Exception error) {
            handleFailure(event, error);
        }
    }

    private boolean claim(OutboxEventDO event) {
        LocalDateTime now = LocalDateTime.now();
        return outboxEventMapper.claimPending(
            event.getId(),
            now,
            now.minusSeconds(sendingLeaseSeconds)
        ) == 1;
    }

    private void publish(OutboxEventDO event) throws Exception {
        validateEvent(event);
        String key = resolveKey(event);
        kafkaTemplate.send(event.getTopic(), key, event.getPayload())
            .get(sendTimeoutSeconds, TimeUnit.SECONDS);
        log.debug("Order outbox event delivered: id={}, topic={}, eventId={}",
            event.getId(), event.getTopic(), event.getEventId());
    }

    private void validateEvent(OutboxEventDO event) {
        if (event.getTopic() == null || event.getTopic().isBlank()) {
            throw new IllegalArgumentException("Outbox event topic is required");
        }
        if (event.getPayload() == null || event.getPayload().isBlank()) {
            throw new IllegalArgumentException("Outbox event payload is required");
        }
    }

    private String resolveKey(OutboxEventDO event) {
        return event.getEventKey() == null || event.getEventKey().isBlank()
            ? event.getEventId()
            : event.getEventKey();
    }

    private void markSent(OutboxEventDO event) {
        if (outboxEventMapper.markSent(event.getId(), LocalDateTime.now()) != 1) {
            throw new IllegalStateException("Order outbox event state changed before SENT update");
        }
    }

    private void handleFailure(OutboxEventDO event, Exception error) {
        int attempts = event.getAttempts() == null ? 1 : event.getAttempts() + 1;
        boolean exhausted = error instanceof IllegalArgumentException || attempts >= maxAttempts;
        String status = exhausted ? OutboxEventDO.STATUS_FAILED : OutboxEventDO.STATUS_PENDING;
        LocalDateTime failedAt = LocalDateTime.now();
        LocalDateTime nextAttemptAt = exhausted ? null : failedAt.plusSeconds(retryBackoffSeconds);
        outboxEventMapper.markAttemptFailed(
            event.getId(),
            status,
            truncate(error.getMessage()),
            nextAttemptAt,
            failedAt
        );
        if (exhausted) {
            log.error("Order outbox event parked as FAILED: attempts={}, eventId={}",
                attempts, event.getEventId(), error);
        } else {
            log.warn("Order outbox delivery failed and will retry: attempt={}, eventId={}, nextAttemptAt={}",
                attempts, event.getEventId(), nextAttemptAt, error);
        }
    }

    private String truncate(String message) {
        if (message == null) return null;
        return message.length() > 900 ? message.substring(0, 900) : message;
    }
}
