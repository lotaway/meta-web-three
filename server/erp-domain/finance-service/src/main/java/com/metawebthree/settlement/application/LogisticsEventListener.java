package com.metawebthree.settlement.application;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.EventType;
import com.metawebthree.event.domain.LogisticsDeliveredEvent;
import com.metawebthree.finance.infrastructure.event.ProcessedFinanceEventStore;
import lombok.extern.slf4j.Slf4j;
import org.springframework.kafka.annotation.DltHandler;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.annotation.RetryableTopic;
import org.springframework.kafka.retrytopic.DltStrategy;
import org.springframework.retry.annotation.Backoff;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;

import java.math.BigDecimal;

@Slf4j
@Component
public class LogisticsEventListener {

    private final LogisticsSettlementApplicationService settlementService;
    private final ObjectMapper objectMapper;
    private final ProcessedFinanceEventStore processedEventStore;

    public LogisticsEventListener(LogisticsSettlementApplicationService settlementService,
                                   ObjectMapper objectMapper,
                                   ProcessedFinanceEventStore processedEventStore) {
        this.settlementService = settlementService;
        this.objectMapper = objectMapper;
        this.processedEventStore = processedEventStore;
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = "logistics.delivered", groupId = "settlement-service")
    @Transactional
    public void onLogisticsDelivered(String message) {
        try {
            LogisticsDeliveredEvent event = objectMapper.readValue(message, LogisticsDeliveredEvent.class);
            validateEvent(event);
            if (!processedEventStore.markProcessed(event.getEventId(), "settlement-service", "logistics.delivered")) {
                log.info("Skipping duplicate logistics event: eventId={}", event.getEventId());
                return;
            }
            if (settlementService.findByTrackingNo(event.getTrackingNo()) != null) {
                log.info("Skipping duplicate logistics delivery: trackingNo={}", event.getTrackingNo());
                return;
            }
            Long settlementId = settlementService.autoCreateSettlement(
                event.getTrackingNo(), event.getOrderNo(), event.getCarrierId(),
                event.getCarrierName(), event.getFreight());
            log.info("Auto-created logistics settlement: trackingNo={}, settlementId={}",
                event.getTrackingNo(), settlementId);
        } catch (Exception error) {
            log.error("Failed to process logistics.delivered event", error);
            throw new IllegalStateException("Logistics delivery event processing failed", error);
        }
    }

    private void validateEvent(LogisticsDeliveredEvent event) {
        if (event.getEventType() != EventType.LOGISTICS_DELIVERED) {
            throw new IllegalArgumentException("Unexpected logistics event type");
        }
        required(event.getEventId(), "eventId");
        if (event.getTimestamp() == null) throw new IllegalArgumentException("timestamp is required");
        required(event.getTrackingNo(), "trackingNo");
        required(event.getOrderNo(), "orderNo");
        required(event.getCarrierName(), "carrierName");
        if (event.getCarrierId() == null) throw new IllegalArgumentException("carrierId is required");
        BigDecimal freight = event.getFreight();
        if (freight == null || freight.signum() < 0) {
            throw new IllegalArgumentException("freight must be zero or greater");
        }
    }

    private void required(String value, String field) {
        if (value == null || value.isBlank()) throw new IllegalArgumentException(field + " is required");
    }

    @DltHandler
    public void onDeadLetter(String message) {
        log.error("logistics.delivered event moved to DLT: payloadLength={}",
            message == null ? 0 : message.length());
    }
}
