package com.metawebthree.settlement.application;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import lombok.extern.slf4j.Slf4j;
import org.springframework.kafka.annotation.DltHandler;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.annotation.RetryableTopic;
import org.springframework.kafka.retrytopic.DltStrategy;
import org.springframework.retry.annotation.Backoff;
import org.springframework.stereotype.Component;

import java.math.BigDecimal;
import java.util.Map;

@Slf4j
@Component
public class LogisticsEventListener {

    private final LogisticsSettlementApplicationService settlementService;
    private final ObjectMapper objectMapper;

    public LogisticsEventListener(LogisticsSettlementApplicationService settlementService,
                                   ObjectMapper objectMapper) {
        this.settlementService = settlementService;
        this.objectMapper = objectMapper;
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = "${event.kafka.topic.prefix:logistics.}logistics.delivered", groupId = "settlement-service")
    public void onLogisticsDelivered(String message) {
        try {
            Map<String, Object> event = objectMapper.readValue(message, new TypeReference<>() {});
            validateEvent(event);
            String trackingNo = requiredString(event, "trackingNo");
            if (settlementService.findByTrackingNo(trackingNo) != null) {
                log.info("Skipping duplicate logistics delivery: trackingNo={}", trackingNo);
                return;
            }
            Long carrierId = requiredLong(event, "carrierId");
            String carrierName = requiredString(event, "carrierName");
            String orderNo = requiredString(event, "orderNo");
            BigDecimal freight = requiredAmount(event, "freight");
            Long settlementId = settlementService.autoCreateSettlement(
                trackingNo, orderNo, carrierId, carrierName, freight);
            log.info("Auto-created logistics settlement: trackingNo={}, settlementId={}",
                trackingNo, settlementId);
        } catch (Exception error) {
            log.error("Failed to process logistics.delivered event", error);
            throw new IllegalStateException("Logistics delivery event processing failed", error);
        }
    }

    private void validateEvent(Map<String, Object> event) {
        if (!"logistics.delivered".equals(event.get("eventType"))) {
            throw new IllegalArgumentException("Unexpected logistics event type");
        }
        requiredString(event, "eventId");
        requiredString(event, "timestamp");
    }

    private String requiredString(Map<String, Object> event, String field) {
        Object value = event.get(field);
        if (!(value instanceof String text) || text.isBlank()) {
            throw new IllegalArgumentException(field + " is required");
        }
        return text;
    }

    private Long requiredLong(Map<String, Object> event, String field) {
        Object value = event.get(field);
        if (!(value instanceof Number number)) {
            throw new IllegalArgumentException(field + " is required");
        }
        return new BigDecimal(number.toString()).longValueExact();
    }

    private BigDecimal requiredAmount(Map<String, Object> event, String field) {
        Object value = event.get(field);
        if (value == null) throw new IllegalArgumentException(field + " is required");
        BigDecimal amount = new BigDecimal(value.toString());
        if (amount.signum() < 0) throw new IllegalArgumentException(field + " cannot be negative");
        return amount;
    }

    @DltHandler
    public void onDeadLetter(String message) {
        log.error("logistics.delivered event moved to DLT: payloadLength={}",
            message == null ? 0 : message.length());
    }
}
