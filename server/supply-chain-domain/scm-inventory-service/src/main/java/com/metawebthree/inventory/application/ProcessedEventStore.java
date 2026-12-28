package com.metawebthree.inventory.application;

import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.inventory.domain.entity.ProcessedEvent;
import com.metawebthree.inventory.infrastructure.persistence.mapper.ProcessedEventMapper;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.stereotype.Component;

import java.time.LocalDateTime;

@Component
public class ProcessedEventStore {

    private final ProcessedEventMapper processedEventMapper;

    public ProcessedEventStore(ProcessedEventMapper processedEventMapper) {
        this.processedEventMapper = processedEventMapper;
    }

    public boolean isProcessed(String eventId, String consumerGroup) {
        requireIdentity(eventId, consumerGroup);
        return processedEventMapper.countByEvent(eventId, consumerGroup) > 0;
    }

    public void markProcessed(String eventId, String consumerGroup) {
        requireIdentity(eventId, consumerGroup);
        ProcessedEvent record = new ProcessedEvent();
        record.setId(IdWorker.getId());
        record.setEventId(eventId);
        record.setConsumerGroup(consumerGroup);
        record.setProcessedAt(LocalDateTime.now());
        try {
            processedEventMapper.insert(record);
        } catch (DuplicateKeyException ignored) {
        }
    }

    private void requireIdentity(String eventId, String consumerGroup) {
        if (eventId == null || eventId.isBlank() || consumerGroup == null || consumerGroup.isBlank()) {
            throw new IllegalArgumentException("Event ID and consumer group are required");
        }
    }
}
