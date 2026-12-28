package com.metawebthree.finance.infrastructure.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.BaseEvent;
import com.metawebthree.event.EventType;
import com.metawebthree.event.domain.AccountBalanceChangedEvent;
import com.metawebthree.event.domain.AccountCreatedEvent;
import lombok.extern.slf4j.Slf4j;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.kafka.support.SendResult;
import org.springframework.stereotype.Component;

import java.math.BigDecimal;
import java.time.Instant;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;

@Slf4j
@Component
public class FinanceDomainEventPublisher {

    private final KafkaTemplate<String, String> kafkaTemplate;
    private final ObjectMapper objectMapper;

    public FinanceDomainEventPublisher(KafkaTemplate<String, String> kafkaTemplate,
                                         ObjectMapper objectMapper) {
        this.kafkaTemplate = kafkaTemplate;
        this.objectMapper = objectMapper;
    }

    public void publishAccountCreated(Long accountId, String accountNo, String accountName, String accountType) {
        AccountCreatedEvent event = AccountCreatedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.ACCOUNT_CREATED)
            .timestamp(Instant.now())
            .accountId(accountId)
            .accountNo(accountNo)
            .accountName(accountName)
            .accountType(accountType)
            .build();
        publish(event, accountId);
    }

    public void publishAccountBalanceChanged(Long accountId, String accountNo,
            BigDecimal beforeBalance, BigDecimal afterBalance, String changeType) {
        AccountBalanceChangedEvent event = AccountBalanceChangedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.ACCOUNT_BALANCE_CHANGED)
            .timestamp(Instant.now())
            .accountId(accountId)
            .accountNo(accountNo)
            .beforeBalance(beforeBalance)
            .afterBalance(afterBalance)
            .changeType(changeType)
            .build();
        publish(event, accountId);
    }

    private void publish(BaseEvent event, Long aggregateId) {
        String topic = event.getEventType().getTopic();
        String key = aggregateId == null ? event.getEventId() : aggregateId.toString();
        try {
            String message = objectMapper.writeValueAsString(event);
            CompletableFuture<SendResult<String, String>> future = kafkaTemplate.send(topic, key, message);
            future.whenComplete((result, error) -> logSendResult(topic, event, result, error));
        } catch (JsonProcessingException error) {
            throw new IllegalStateException("Failed to serialize finance event: " + topic, error);
        }
    }

    private void logSendResult(String topic, BaseEvent event,
                               SendResult<String, String> result, Throwable error) {
        if (error != null) {
            log.error("Failed to publish finance event: topic={}, eventId={}",
                topic, event.getEventId(), error);
            return;
        }
        log.debug("Finance event published: topic={}, eventId={}, partition={}, offset={}",
            topic, event.getEventId(), result.getRecordMetadata().partition(),
            result.getRecordMetadata().offset());
    }
}
