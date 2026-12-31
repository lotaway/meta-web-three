package com.metawebthree.eventops;

import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

import org.apache.kafka.clients.consumer.Consumer;
import org.apache.kafka.clients.consumer.ConsumerRecord;
import org.apache.kafka.clients.consumer.ConsumerRecords;
import org.apache.kafka.clients.consumer.OffsetAndMetadata;
import org.apache.kafka.clients.producer.ProducerRecord;
import org.apache.kafka.common.TopicPartition;
import org.apache.kafka.common.header.Header;
import org.apache.kafka.common.header.internals.RecordHeaders;
import org.springframework.kafka.core.ConsumerFactory;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.stereotype.Service;

@Service
public class DltReplayService {

    private static final int DEFAULT_MAX_RECORDS = 20;
    private static final int MAX_RECORDS = 100;
    private static final String ORIGINAL_TOPIC_HEADER = "kafka_dlt-original-topic";
    private static final String ORIGINAL_TIMESTAMP_HEADER = "kafka_dlt-original-timestamp";
    private static final String ORIGINAL_PARTITION_HEADER = "kafka_dlt-original-partition";

    private final ConsumerFactory<String, String> consumerFactory;
    private final KafkaTemplate<String, String> kafkaTemplate;

    public DltReplayService(ConsumerFactory<String, String> consumerFactory,
                            KafkaTemplate<String, String> kafkaTemplate) {
        this.consumerFactory = consumerFactory;
        this.kafkaTemplate = kafkaTemplate;
    }

    public DltReplayResult replay(DltReplayRequest request) {
        validate(request);
        boolean dryRun = request.dryRun() == null || request.dryRun();
        int maxRecords = request.maxRecords() == null ? DEFAULT_MAX_RECORDS : request.maxRecords();
        ReplayState state = new ReplayState();
        try (Consumer<String, String> consumer = consumerFactory.createConsumer(
                replayGroupId(request.dltTopic(), request.originalTopic()))) {
            consumer.subscribe(List.of(request.dltTopic()));
            readRecords(consumer, request, maxRecords, dryRun, state);
            commitOffsets(consumer, dryRun, state.offsets);
        } catch (IllegalArgumentException error) {
            throw error;
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("DLT replay was interrupted", error);
        } catch (Exception error) {
            throw new IllegalStateException("DLT replay failed: " + error.getMessage(), error);
        }
        return new DltReplayResult(request.dltTopic(), request.originalTopic(), dryRun,
                state.previews.size(), state.replayed, state.previews);
    }

    private void readRecords(Consumer<String, String> consumer, DltReplayRequest request,
            int maxRecords, boolean dryRun, ReplayState state) throws Exception {
        int emptyPolls = 0;
        while (state.previews.size() < maxRecords && emptyPolls < 2) {
            ConsumerRecords<String, String> records = consumer.poll(Duration.ofSeconds(2));
            if (records.isEmpty()) {
                emptyPolls++;
                continue;
            }
            emptyPolls = 0;
            processRecords(records, request, maxRecords, dryRun, state);
        }
    }

    private void processRecords(ConsumerRecords<String, String> records, DltReplayRequest request,
            int maxRecords, boolean dryRun, ReplayState state) throws Exception {
        for (ConsumerRecord<String, String> record : records) {
            if (state.previews.size() >= maxRecords) {
                break;
            }
            processRecord(record, request.originalTopic(), dryRun, state);
        }
    }

    private void processRecord(ConsumerRecord<String, String> record, String requestedOriginalTopic,
            boolean dryRun, ReplayState state) throws Exception {
        String originalTopic = headerValue(record, ORIGINAL_TOPIC_HEADER);
        if (originalTopic == null || originalTopic.isBlank()) {
            throw new IllegalArgumentException("DLT record is missing its original topic header");
        }
        if (!requestedOriginalTopic.equals(originalTopic)) {
            advanceOffset(record, state.offsets);
            return;
        }
        state.previews.add(preview(record));
        if (!dryRun) {
            replayRecord(record, requestedOriginalTopic);
            state.replayed++;
        }
        advanceOffset(record, state.offsets);
    }

    private void advanceOffset(ConsumerRecord<String, String> record,
            Map<TopicPartition, OffsetAndMetadata> offsets) {
        TopicPartition partition = new TopicPartition(record.topic(), record.partition());
        offsets.put(partition, new OffsetAndMetadata(record.offset() + 1));
    }

    private void commitOffsets(Consumer<String, String> consumer, boolean dryRun,
            Map<TopicPartition, OffsetAndMetadata> offsets) {
        if (!dryRun && !offsets.isEmpty()) {
            consumer.commitSync(offsets);
        }
    }

    private String replayGroupId(String dltTopic, String originalTopic) {
        try {
            byte[] digest = MessageDigest.getInstance("SHA-256")
                    .digest((dltTopic + ":" + originalTopic).getBytes(StandardCharsets.UTF_8));
            return "manual-dlt-replay-" + HexFormat.of().formatHex(digest);
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException("SHA-256 is unavailable", error);
        }
    }

    private void validate(DltReplayRequest request) {
        if (request == null || request.dltTopic() == null || request.dltTopic().isBlank()
                || request.originalTopic() == null || request.originalTopic().isBlank()) {
            throw new IllegalArgumentException("DLT topic and original topic are required");
        }
        validateTopicPair(request.dltTopic(), request.originalTopic());
        int maxRecords = request.maxRecords() == null ? DEFAULT_MAX_RECORDS : request.maxRecords();
        if (maxRecords < 1 || maxRecords > MAX_RECORDS) {
            throw new IllegalArgumentException("maxRecords must be between 1 and " + MAX_RECORDS);
        }
    }

    private void validateTopicPair(String dltTopic, String originalTopic) {
        if (!(dltTopic.endsWith("-dlt") || dltTopic.endsWith(".dlt") || dltTopic.endsWith(".DLT"))) {
            throw new IllegalArgumentException("Only DLT topics can be replayed");
        }
        if (dltTopic.equals(originalTopic) || isDltTopic(originalTopic)) {
            throw new IllegalArgumentException("Original topic cannot be a DLT topic");
        }
    }

    private boolean isDltTopic(String topic) {
        return topic.endsWith("-dlt") || topic.endsWith(".dlt") || topic.endsWith(".DLT");
    }

    private void replayRecord(ConsumerRecord<String, String> record, String originalTopic) throws Exception {
        RecordHeaders headers = new RecordHeaders();
        for (Header header : record.headers()) {
            if (!header.key().startsWith("kafka_dlt-")) {
                headers.add(header.key(), header.value());
            }
        }
        ProducerRecord<String, String> replay = new ProducerRecord<>(
                originalTopic, parseIntegerHeader(record, ORIGINAL_PARTITION_HEADER),
                parseLongHeader(record, ORIGINAL_TIMESTAMP_HEADER), record.key(), record.value(), headers);
        kafkaTemplate.send(replay).get(10, TimeUnit.SECONDS);
    }

    private DltReplayRecord preview(ConsumerRecord<String, String> record) {
        return new DltReplayRecord(record.partition(), record.offset(), record.key(),
                record.value() == null ? 0 : record.value().length(),
                payloadHash(record.value()), headerNames(record));
    }

    private String headerValue(ConsumerRecord<String, String> record, String name) {
        Header header = record.headers().lastHeader(name);
        return header == null || header.value() == null
                ? null
                : new String(header.value(), StandardCharsets.UTF_8);
    }

    private Long parseLongHeader(ConsumerRecord<String, String> record, String name) {
        Header header = record.headers().lastHeader(name);
        if (header == null || header.value() == null || header.value().length == 0) {
            return null;
        }
        if (header.value().length == Long.BYTES) {
            return ByteBuffer.wrap(header.value()).getLong();
        }
        return parseLongHeaderValue(header.value(), name);
    }

    private Long parseLongHeaderValue(byte[] bytes, String name) {
        try {
            return Long.parseLong(new String(bytes, StandardCharsets.UTF_8));
        } catch (NumberFormatException error) {
            throw new IllegalArgumentException("Invalid DLT metadata header: " + name, error);
        }
    }

    private Integer parseIntegerHeader(ConsumerRecord<String, String> record, String name) {
        Header header = record.headers().lastHeader(name);
        if (header == null || header.value() == null || header.value().length == 0) {
            return null;
        }
        if (header.value().length == Integer.BYTES) {
            return ByteBuffer.wrap(header.value()).getInt();
        }
        return parseIntegerHeaderValue(header.value(), name);
    }

    private Integer parseIntegerHeaderValue(byte[] bytes, String name) {
        try {
            return Integer.parseInt(new String(bytes, StandardCharsets.UTF_8));
        } catch (NumberFormatException error) {
            throw new IllegalArgumentException("Invalid DLT metadata header: " + name, error);
        }
    }

    private List<String> headerNames(ConsumerRecord<String, String> record) {
        List<String> names = new ArrayList<>();
        for (Header header : record.headers()) {
            if (!header.key().startsWith("kafka_dlt-")) {
                names.add(header.key());
            }
        }
        return List.copyOf(names);
    }

    private String payloadHash(String payload) {
        if (payload == null) {
            return "null";
        }
        try {
            return HexFormat.of().formatHex(
                    MessageDigest.getInstance("SHA-256").digest(payload.getBytes(StandardCharsets.UTF_8)));
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException("SHA-256 is unavailable", error);
        }
    }

    private static final class ReplayState {
        private final List<DltReplayRecord> previews = new ArrayList<>();
        private final Map<TopicPartition, OffsetAndMetadata> offsets = new HashMap<>();
        private int replayed;
    }
}
