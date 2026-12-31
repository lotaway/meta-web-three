package com.metawebthree.digitaltwin.kafka;

import org.springframework.stereotype.Repository;

@Repository
public class MybatisProcessedDigitalTwinEventStore implements ProcessedDigitalTwinEventStore {

    private final DigitalTwinProcessedEventMapper mapper;

    public MybatisProcessedDigitalTwinEventStore(DigitalTwinProcessedEventMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public boolean markProcessed(String eventId, String consumerGroup, String topic) {
        return mapper.insertIfAbsent(eventId, consumerGroup, topic) == 1;
    }
}
