package com.metawebthree.finance.infrastructure.event;

import org.springframework.stereotype.Repository;

@Repository
public class MybatisProcessedFinanceEventStore implements ProcessedFinanceEventStore {

    private final FinanceProcessedEventMapper mapper;

    public MybatisProcessedFinanceEventStore(FinanceProcessedEventMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public boolean markProcessed(String eventId, String consumerGroup, String topic) {
        return mapper.insertIfAbsent(eventId, consumerGroup, topic) == 1;
    }
}
