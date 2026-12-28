package com.metawebthree.inventory.application;

import com.metawebthree.inventory.domain.entity.ProcessedEvent;
import com.metawebthree.inventory.infrastructure.persistence.mapper.ProcessedEventMapper;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.dao.DuplicateKeyException;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class ProcessedEventStoreTest {

    private ProcessedEventMapper mapper;
    private ProcessedEventStore store;

    @BeforeEach
    void setUp() {
        mapper = mock(ProcessedEventMapper.class);
        store = new ProcessedEventStore(mapper);
    }

    @Test
    void unprocessedEventIsNotFound() {
        when(mapper.countByEvent("evt-1", "inventory-service")).thenReturn(0);

        assertFalse(store.isProcessed("evt-1", "inventory-service"));
        verify(mapper).countByEvent("evt-1", "inventory-service");
    }

    @Test
    void processedEventIsFound() {
        when(mapper.countByEvent("evt-1", "inventory-service")).thenReturn(1);

        assertTrue(store.isProcessed("evt-1", "inventory-service"));
        verify(mapper, never()).insert(any());
    }

    @Test
    void successfulProcessingIsRecorded() {
        when(mapper.insert(any(ProcessedEvent.class))).thenReturn(1);

        store.markProcessed("evt-1", "inventory-service");

        verify(mapper).insert(any(ProcessedEvent.class));
    }

    @Test
    void duplicateInsertRaceDoesNotFailProcessing() {
        when(mapper.insert(any(ProcessedEvent.class))).thenThrow(new DuplicateKeyException("dup"));

        store.markProcessed("evt-1", "inventory-service");

        verify(mapper).insert(any(ProcessedEvent.class));
    }
}
