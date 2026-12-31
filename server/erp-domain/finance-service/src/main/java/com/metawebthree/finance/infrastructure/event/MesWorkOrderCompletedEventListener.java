package com.metawebthree.finance.infrastructure.event;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.EventType;
import com.metawebthree.event.domain.MesTaskCompletedEvent;
import com.metawebthree.event.domain.MesWorkOrderCompletedEvent;
import com.metawebthree.finance.application.command.cost.CostCommandService;
import com.metawebthree.finance.application.command.cost.dto.ActualCostCreateCommand;
import com.metawebthree.finance.application.event.WorkOrderCompletionProcessor;
import com.metawebthree.finance.domain.repository.cost.ActualCostRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.annotation.DltHandler;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.annotation.RetryableTopic;
import org.springframework.kafka.retrytopic.DltStrategy;
import org.springframework.retry.annotation.Backoff;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;

import java.math.BigDecimal;
import java.time.LocalDate;

@Component
public class MesWorkOrderCompletedEventListener implements WorkOrderCompletionProcessor {

    private static final Logger log = LoggerFactory.getLogger(MesWorkOrderCompletedEventListener.class);
    private static final String DEFAULT_COST_TYPE = "PRODUCTION";
    private static final String DEFAULT_CURRENCY = "CNY";
    private static final Long DEFAULT_CREATED_BY = 0L;

    private final CostCommandService costCommandService;
    private final ActualCostRepository actualCostRepository;
    private final ObjectMapper objectMapper;
    private final ProcessedFinanceEventStore processedEventStore;

    public MesWorkOrderCompletedEventListener(CostCommandService costCommandService,
                                               ActualCostRepository actualCostRepository,
                                               ObjectMapper objectMapper,
                                               ProcessedFinanceEventStore processedEventStore) {
        this.costCommandService = costCommandService;
        this.actualCostRepository = actualCostRepository;
        this.objectMapper = objectMapper;
        this.processedEventStore = processedEventStore;
    }

    @Override
    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = EventType.MES_WORK_ORDER_COMPLETED_TOPIC, groupId = "finance-service")
    @Transactional
    public void onWorkOrderCompleted(String message) {
        try {
            MesWorkOrderCompletedEvent event = objectMapper.readValue(message, MesWorkOrderCompletedEvent.class);
            validateWorkOrderEvent(event);
            if (!processedEventStore.markProcessed(
                    event.getEventId(), "finance-service", EventType.MES_WORK_ORDER_COMPLETED_TOPIC)) {
                log.info("Skipping duplicate MES completion event: eventId={}", event.getEventId());
                return;
            }
            if (!actualCostRepository.findByProductionOrderNo(event.getWorkOrderNo()).isEmpty()) {
                log.info("Skipping duplicate MES completion event: eventId={}, workOrderNo={}",
                    event.getEventId(), event.getWorkOrderNo());
                return;
            }
            createActualCostRecord(event);
        } catch (Exception error) {
            log.error("Failed to process MES work order completed event", error);
            throw new IllegalStateException("MES work order completion event processing failed", error);
        }
    }

    private void validateWorkOrderEvent(MesWorkOrderCompletedEvent event) {
        if (event.getEventType() != EventType.MES_WORK_ORDER_COMPLETED) {
            throw new IllegalArgumentException("Unexpected MES work order event type");
        }
        if (event.getEventId() == null || event.getEventId().isBlank()) {
            throw new IllegalArgumentException("eventId is required");
        }
        if (event.getWorkOrderId() == null) {
            throw new IllegalArgumentException("workOrderId is required");
        }
        if (event.getWorkOrderNo() == null || event.getWorkOrderNo().isBlank()) {
            throw new IllegalArgumentException("workOrderNo is required");
        }
        if (event.getProductCode() == null || event.getProductCode().isBlank()) {
            throw new IllegalArgumentException("productCode is required");
        }
        if (event.getQuantity() == null || event.getQuantity() <= 0) {
            throw new IllegalArgumentException("quantity must be positive");
        }
    }

    private void createActualCostRecord(MesWorkOrderCompletedEvent event) {
        ActualCostCreateCommand command = buildCostCommand(event);
        costCommandService.createActualCost(command);
        log.info("Auto-created actual cost record for MES work order: {}", event.getWorkOrderNo());
    }

    private ActualCostCreateCommand buildCostCommand(MesWorkOrderCompletedEvent event) {
        ActualCostCreateCommand command = new ActualCostCreateCommand();
        command.setProductionOrderNo(event.getWorkOrderNo());
        command.setProductCode(event.getProductCode());
        command.setProductName("From MES: " + event.getWorkOrderNo());
        command.setCostDate(LocalDate.now());
        command.setQuantity(BigDecimal.valueOf(event.getQuantity()));
        command.setActualMaterialCost(BigDecimal.ZERO);
        command.setActualLaborCost(BigDecimal.ZERO);
        command.setActualOverheadCost(BigDecimal.ZERO);
        command.setCostType(DEFAULT_COST_TYPE);
        command.setCreatedBy(DEFAULT_CREATED_BY);
        command.setCurrency(DEFAULT_CURRENCY);
        command.setRemark("Auto-created from MES work order completion: " + event.getWorkOrderNo());
        return command;
    }

    @Override
    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = EventType.MES_TASK_COMPLETED_TOPIC, groupId = "finance-service")
    public void onTaskCompleted(String message) {
        try {
            MesTaskCompletedEvent event = objectMapper.readValue(message, MesTaskCompletedEvent.class);
            if (event.getEventType() != EventType.MES_TASK_COMPLETED
                || event.getTaskId() == null
                || event.getWorkOrderId() == null) {
                throw new IllegalArgumentException("MES task completion event is incomplete");
            }
            log.debug("Received MES task completed event: eventId={}, taskId={}",
                event.getEventId(), event.getTaskId());
        } catch (Exception error) {
            log.error("Failed to process MES task completed event", error);
            throw new IllegalStateException("MES task completion event processing failed", error);
        }
    }

    @DltHandler
    public void onDeadLetter(String message) {
        log.error("MES completion event moved to DLT: payloadLength={}", message == null ? 0 : message.length());
    }
}
