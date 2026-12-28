package com.metawebthree.dom.infrastructure.event;

import com.metawebthree.dom.domain.entity.DomOrder;
import com.metawebthree.dom.domain.entity.FulfillmentPlan;
import com.metawebthree.dom.domain.service.DomDomainEventPublisher;
import com.metawebthree.event.EventPublisher;
import com.metawebthree.event.EventType;
import com.metawebthree.event.domain.DomOrderCreatedEvent;
import com.metawebthree.event.domain.DomOrderFulfilledEvent;
import com.metawebthree.event.domain.DomOrderSourcedEvent;
import org.springframework.stereotype.Component;

import java.time.Instant;
import java.util.UUID;

@Component
public class DomDomainEventPublisherImpl implements DomDomainEventPublisher {

    private final EventPublisher eventPublisher;

    public DomDomainEventPublisherImpl(EventPublisher eventPublisher) {
        this.eventPublisher = eventPublisher;
    }

    @Override
    public void publishDomOrderCreated(DomOrder order) {
        DomOrderCreatedEvent event = DomOrderCreatedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.DOM_ORDER_CREATED)
            .timestamp(Instant.now())
            .domOrderId(order.getId())
            .domOrderNo(order.getDomOrderNo())
            .originalOrderNo(order.getOriginalOrderNo())
            .customerId(order.getCustomerId())
            .customerName(order.getCustomerName())
            .totalAmount(order.getTotalAmount())
            .currency(order.getCurrency())
            .priority(order.getPriority())
            .sourcingStrategy(order.getSourcingStrategy() == null ? null : order.getSourcingStrategy().name())
            .region(order.getRegion())
            .build();
        eventPublisher.publish(event, aggregateKey(order.getId(), order.getDomOrderNo()));
    }

    @Override
    public void publishDomOrderSourced(DomOrder order, FulfillmentPlan plan) {
        DomOrderSourcedEvent event = DomOrderSourcedEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.DOM_ORDER_SOURCED)
            .timestamp(Instant.now())
            .domOrderId(order.getId())
            .domOrderNo(order.getDomOrderNo())
            .fulfillmentPlanId(plan.getId())
            .totalLines(plan.getTotalLines())
            .fulfilledLines(plan.getFulfilledLines())
            .partiallyFulfilledLines(plan.getPartiallyFulfilledLines())
            .unfulfilledLines(plan.getUnfulfilledLines())
            .status(plan.getStatus() == null ? null : plan.getStatus().name())
            .build();
        eventPublisher.publish(event, aggregateKey(order.getId(), order.getDomOrderNo()));
    }

    @Override
    public void publishDomOrderFulfilled(DomOrder order, FulfillmentPlan plan) {
        DomOrderFulfilledEvent event = DomOrderFulfilledEvent.builder()
            .eventId(UUID.randomUUID().toString())
            .eventType(EventType.DOM_ORDER_FULFILLED)
            .timestamp(Instant.now())
            .domOrderId(order.getId())
            .domOrderNo(order.getDomOrderNo())
            .fulfillmentPlanId(plan.getId())
            .totalLines(plan.getTotalLines())
            .fulfilledLines(plan.getFulfilledLines())
            .partiallyFulfilledLines(plan.getPartiallyFulfilledLines())
            .unfulfilledLines(plan.getUnfulfilledLines())
            .status(plan.getStatus() == null ? null : plan.getStatus().name())
            .build();
        eventPublisher.publish(event, aggregateKey(order.getId(), order.getDomOrderNo()));
    }

    private String aggregateKey(Long id, String orderNo) {
        if (id != null) return id.toString();
        return orderNo;
    }
}
