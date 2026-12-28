package com.metawebthree.finance.infrastructure.event;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.EventType;
import com.metawebthree.event.domain.MesTaskCompletedEvent;
import com.metawebthree.event.domain.MesWorkOrderCompletedEvent;
import com.metawebthree.finance.application.command.cost.CostCommandService;
import com.metawebthree.finance.application.command.cost.dto.ActualCostCreateCommand;
import com.metawebthree.finance.application.event.WorkOrderCompletionProcessor;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.stereotype.Component;

import java.math.BigDecimal;
import java.time.LocalDate;

@Component
public class MesWorkOrderCompletedEventListener implements WorkOrderCompletionProcessor {

    private static final Logger log = LoggerFactory.getLogger(MesWorkOrderCompletedEventListener.class);
    private static final String DEFAULT_COST_TYPE = "PRODUCTION";
    private static final String DEFAULT_CURRENCY = "CNY";
    private static final Long DEFAULT_CREATED_BY = 0L;

    private final CostCommandService costCommandService;
    private final ObjectMapper objectMapper;

    public MesWorkOrderCompletedEventListener(CostCommandService costCommandService,
                                               ObjectMapper objectMapper) {
        this.costCommandService = costCommandService;
        this.objectMapper = objectMapper;
    }

    @Override
    @KafkaListener(topics = EventType.MES_WORK_ORDER_COMPLETED_TOPIC, groupId = "finance-service")
    public void onWorkOrderCompleted(String message) {
        try {
            MesWorkOrderCompletedEvent event = objectMapper.readValue(message, MesWorkOrderCompletedEvent.class);
            validate(event);
            createActualCostRecord(event);
        } catch (Exception error) {
            log.error("Failed to process MES work order completed event", error);
            throw new IllegalStateException("MES work order completion event processing failed", error);
        }
    }

    private void validate(MesWorkOrderCompletedEvent event) {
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
    @KafkaListener(topics = EventType.MES_TASK_COMPLETED_TOPIC, groupId = "finance-service")
    public void onTaskCompleted(String message) {
        try {
            MesTaskCompletedEvent event = objectMapper.readValue(message, MesTaskCompletedEvent.class);
            log.debug("Received MES task completed event: eventId={}, taskId={}",
                event.getEventId(), event.getTaskId());
        } catch (Exception error) {
            log.error("Failed to parse MES task completed event", error);
            throw new IllegalStateException("MES task completion event parsing failed", error);
        }
    }
}
