package com.metawebthree.finance.infrastructure.event;

public interface ProcessedFinanceEventStore {
    boolean markProcessed(String eventId, String consumerGroup, String topic);
}
