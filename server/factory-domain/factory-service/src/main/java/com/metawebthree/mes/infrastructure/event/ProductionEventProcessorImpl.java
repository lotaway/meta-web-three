package com.metawebthree.mes.infrastructure.event;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.event.EventType;
import com.metawebthree.mes.application.event.ProductionEventProcessor;
import com.metawebthree.digitaltwin.domain.entity.Workshop;
import com.metawebthree.digitaltwin.domain.repository.WorkshopRepository;
import com.metawebthree.mes.domain.entity.ProcessRoute;
import com.metawebthree.mes.domain.entity.WorkOrder;
import com.metawebthree.mes.domain.repository.ProcessRouteRepository;
import com.metawebthree.mes.domain.repository.WorkOrderRepository;
import com.metawebthree.mes.domain.service.MesDomainService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.annotation.DltHandler;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.annotation.RetryableTopic;
import org.springframework.kafka.retrytopic.DltStrategy;
import org.springframework.kafka.support.KafkaHeaders;
import org.springframework.messaging.handler.annotation.Header;
import org.springframework.messaging.handler.annotation.Payload;
import org.springframework.retry.annotation.Backoff;
import org.springframework.stereotype.Component;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.Map;
import java.util.Objects;

@Component
public class ProductionEventProcessorImpl implements ProductionEventProcessor {

    private static final Logger log = LoggerFactory.getLogger(ProductionEventProcessorImpl.class);
    private static final TypeReference<Map<String, Object>> EVENT_TYPE = new TypeReference<>() {};

    private final MesDomainService mesDomainService;
    private final WorkOrderRepository workOrderRepository;
    private final WorkshopRepository workshopRepository;
    private final ProcessRouteRepository processRouteRepository;
    private final ObjectMapper objectMapper;

    public ProductionEventProcessorImpl(
        MesDomainService mesDomainService,
        WorkOrderRepository workOrderRepository,
        WorkshopRepository workshopRepository,
        ProcessRouteRepository processRouteRepository,
        ObjectMapper objectMapper
    ) {
        this.mesDomainService = mesDomainService;
        this.workOrderRepository = workOrderRepository;
        this.workshopRepository = workshopRepository;
        this.processRouteRepository = processRouteRepository;
        this.objectMapper = objectMapper;
    }

    @RetryableTopic(
        attempts = "3",
        backoff = @Backoff(delay = 1000, multiplier = 2.0),
        dltStrategy = DltStrategy.FAIL_ON_ERROR
    )
    @KafkaListener(topics = EventType.PRODUCTION_EVENTS_TOPIC, groupId = "mes-service")
    public void onProductionEvent(String message) {
        Map<String, Object> eventData;
        try {
            eventData = objectMapper.readValue(message, EVENT_TYPE);
        } catch (JsonProcessingException error) {
            throw new IllegalArgumentException("Invalid production event payload", error);
        }

        if (eventData == null) {
            throw new IllegalArgumentException("Production event payload must be a JSON object");
        }

        Object eventType = eventData.get("event");
        if (!(eventType instanceof String event) || event.isBlank()) {
            throw new IllegalArgumentException("Production event type is missing");
        }

        dispatchEvent(event, eventData);
    }

    private void dispatchEvent(String event, Map<String, Object> eventData) {
        if (ProductionEventType.ORDER_CREATED.name().equals(event)) {
            handleOrderCreated(eventData);
        } else if (ProductionEventType.ORDER_CANCELLED.name().equals(event)) {
            handleOrderCancelled(eventData);
        } else {
            log.info("Ignoring production event type: {}", event);
        }
    }

    @Override
    public void handleOrderCreated(Map<String, Object> eventData) {
        var order = readOrderCreatedData(eventData);
        String workOrderNo = "WO-" + order.orderCode();
        if (isDuplicateOrder(order, workOrderNo)) return;

        Workshop workshop = requireOperatingWorkshop(order.workshopCode());
        ProcessRoute route = requireActiveProcessRoute(order.productCode());
        mesDomainService.createWorkOrder(
            workOrderNo,
            order.productCode(),
            order.productName(),
            order.quantity(),
            workshop.getId().toString(),
            route.getId().toString()
        );
        log.info("Auto-created MES work order from production order: {}", order.orderCode());
    }

    private OrderCreatedData readOrderCreatedData(Map<String, Object> eventData) {
        return new OrderCreatedData(
            requireString(eventData, "orderCode"),
            requireString(eventData, "productCode"),
            requireString(eventData, "productName"),
            requireInteger(eventData, "quantity"),
            requireString(eventData, "workshopCode")
        );
    }

    private boolean isDuplicateOrder(OrderCreatedData order, String workOrderNo) {
        var existing = workOrderRepository.findByWorkOrderNo(workOrderNo);
        if (existing.isEmpty()) return false;

        var workOrder = existing.get();
        if (!Objects.equals(workOrder.getProductCode(), order.productCode())
            || !Objects.equals(workOrder.getProductName(), order.productName())
            || !Objects.equals(workOrder.getQuantity(), order.quantity())) {
            throw new IllegalStateException("Existing MES work order does not match production event: " + order.orderCode());
        }
        log.info("MES work order already exists for production order: {}", order.orderCode());
        return true;
    }

    private Workshop requireOperatingWorkshop(String workshopCode) {
        Workshop workshop = workshopRepository.findByWorkshopCode(workshopCode)
            .orElseThrow(() -> new IllegalStateException("MES workshop not found: " + workshopCode));
        if (workshop.getStatus() != Workshop.WorkshopStatus.OPERATING) {
            throw new IllegalStateException("MES workshop is not operating: " + workshopCode);
        }
        return workshop;
    }

    private ProcessRoute requireActiveProcessRoute(String productCode) {
        return processRouteRepository.findByProductCode(productCode).stream()
            .filter(route -> route.getStatus() == ProcessRoute.RouteStatus.ACTIVE)
            .max(Comparator.comparing(route -> Objects.requireNonNullElse(route.getVersion(), 0)))
            .orElseThrow(() -> new IllegalStateException("Active MES process route not found for product: " + productCode));
    }

    @Override
    public void handleOrderCancelled(Map<String, Object> eventData) {
        String orderCode = requireString(eventData, "orderCode");
        String workOrderNo = "WO-" + orderCode;
        var existing = workOrderRepository.findByWorkOrderNo(workOrderNo);
        if (existing.isEmpty()) {
            log.info("No MES work order exists for cancelled production order: {}", orderCode);
            return;
        }

        var workOrder = existing.get();
        if (workOrder.getStatus() == WorkOrder.WorkOrderStatus.COMPLETED) {
            throw new IllegalStateException("Cannot cancel completed MES work order: " + workOrderNo);
        }
        if (workOrder.getStatus() != WorkOrder.WorkOrderStatus.CANCELLED) {
            mesDomainService.cancelWorkOrder(workOrder.getId());
        }
        log.info("Cancelled MES work order for production order: {}", orderCode);
    }

    @DltHandler
    public void handleDlt(
        @Payload String message,
        @Header(KafkaHeaders.RECEIVED_TOPIC) String topic,
        @Header(value = KafkaHeaders.EXCEPTION_MESSAGE, required = false) String exceptionMessage
    ) {
        log.error("Production event exhausted retries: topic={}, error={}, payloadHash={}, payloadLength={}",
            topic, exceptionMessage, payloadHash(message), message == null ? 0 : message.length());
    }

    private String payloadHash(String message) {
        if (message == null) return "null";
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(message.getBytes(StandardCharsets.UTF_8)));
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException("SHA-256 is unavailable", error);
        }
    }

    private record OrderCreatedData(String orderCode, String productCode, String productName, int quantity, String workshopCode) {}

    private int requireInteger(Map<String, Object> eventData, String field) {
        Object value = eventData.get(field);
        if (!(value instanceof Number number)) {
            throw new IllegalArgumentException("Production event field is missing or invalid: " + field);
        }
        long quantity = number.longValue();
        if (quantity <= 0 || quantity > Integer.MAX_VALUE || number.doubleValue() != quantity) {
            throw new IllegalArgumentException("Production event field is missing or invalid: " + field);
        }
        return (int) quantity;
    }

    private String requireString(Map<String, Object> eventData, String field) {
        Object value = eventData.get(field);
        if (!(value instanceof String text) || text.isBlank()) {
            throw new IllegalArgumentException("Production event field is missing or invalid: " + field);
        }
        return text;
    }
}
