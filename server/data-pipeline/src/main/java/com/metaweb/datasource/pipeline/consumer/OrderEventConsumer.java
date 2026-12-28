package com.metaweb.datasource.pipeline.consumer;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metaweb.datasource.pipeline.model.OrderEvent;
import com.metaweb.datasource.pipeline.service.EtlService;
import lombok.extern.slf4j.Slf4j;
import org.apache.kafka.clients.consumer.ConsumerRecord;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.support.Acknowledgment;
import org.springframework.stereotype.Component;

import java.util.List;

@Slf4j
@Component
public class OrderEventConsumer {

    @Autowired
    private EtlService etlService;

    @Autowired
    private ObjectMapper objectMapper;

    @KafkaListener(
        topics = "${etl.topics.order}",
        containerFactory = "kafkaListenerContainerFactory"
    )
    public void consumeOrderEvents(List<ConsumerRecord<String, String>> records, Acknowledgment ack) {
        log.info("Received {} order events", records.size());
        try {
            for (ConsumerRecord<String, String> record : records) {
                processSingleEvent(record);
            }
            ack.acknowledge();
            log.info("Successfully processed {} order events", records.size());
        } catch (Exception error) {
            log.error("Batch processing failed for order events", error);
            throw error;
        }
    }

    private void processSingleEvent(ConsumerRecord<String, String> record) {
        OrderEvent event;
        try {
            event = objectMapper.readValue(record.value(), OrderEvent.class);
        } catch (JsonProcessingException error) {
            throw invalidEvent(record, error);
        }
        if (event == null || event.getEventId() == null || event.getEventId().isBlank()
            || event.getEventType() == null || event.getEventType().isBlank()
            || event.getEventTime() == null) {
            throw invalidEvent(record, null);
        }
        etlService.processOrderEvent(event);
    }

    private IllegalArgumentException invalidEvent(ConsumerRecord<String, String> record, Throwable cause) {
        return new IllegalArgumentException(
            "Invalid order event at partition " + record.partition() + " offset " + record.offset(),
            cause
        );
    }
}
