package com.metawebthree.digitaltwin.kafka;

public interface ProcessedDigitalTwinEventStore {
    boolean markProcessed(String eventId, String consumerGroup, String topic);
}
