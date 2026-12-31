package com.metawebthree.eventops;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.nio.ByteBuffer;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

import org.apache.kafka.clients.consumer.Consumer;
import org.apache.kafka.clients.consumer.ConsumerConfig;
import org.apache.kafka.clients.consumer.ConsumerRecord;
import org.apache.kafka.clients.consumer.ConsumerRecords;
import org.apache.kafka.clients.consumer.OffsetAndMetadata;
import org.apache.kafka.clients.producer.ProducerRecord;
import org.apache.kafka.common.TopicPartition;
import org.apache.kafka.common.header.Header;
import org.apache.kafka.common.header.internals.RecordHeaders;
import org.springframework.kafka.core.ConsumerFactory;
import org.springframework.kafka.core.DefaultKafkaConsumerFactory;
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
        int maxRecords = request.maxRecords() == null ? DEFAULT_MAX_RECORDS : request.maxRecords();
        boolean dryRun = request.dryRun() == null || request.dryRun();
        String groupId = "manual-dlt-replay-" + request.dltTopic();

        Map<String, Object> properties = new HashMap<>(consumerFactory.getConfigurationProperties());
        properties.put(ConsumerConfig.GROUP_ID_CONFIG, groupId);
        properties.put(ConsumerConfig.ENABLE_AUTO_COMMIT_CONFIG, false);
        properties.put(ConsumerConfig.AUTO_OFFSET_RESET_CONFIG, "earliest");

        List<DltReplayRecord> previews = new ArrayList<>();
        Map<TopicPartition, OffsetAndMetadata> offsets = new HashMap<>();
        int replayed = 0;

        try (Consumer<String, String> consumer =
                     new DefaultKafkaConsumerFactory<String, String>(properties).createConsumer()) {
            consumer.subscribe(List.of(request.dltTopic()));
            int emptyPolls = 0;
            while (previews.size() < maxRecords && emptyPolls < 2) {
                ConsumerRecords<String, String> records = consumer.poll(Duration.ofSeconds(2));
                if (records.isEmpty()) {
                    emptyPolls++;
                    continue;
                }
                emptyPolls = 0;
                for (ConsumerRecord<String, String> record : records) {
                    if (previews.size() >= maxRecords) {
                        break;
                    }
                    String originalTopic = headerValue(record, ORIGINAL_TOPIC_HEADER);
                    if (!request.originalTopic().equals(originalTopic)) {
                        throw new IllegalArgumentException("DLT record original topic does not match the requested topic");
                    }
                    DltReplayRecord preview = preview(record);
                    previews.add(preview);
                    if (!dryRun) {
                        replayRecord(record, request.originalTopic());
                        offsets.put(new TopicPartition(record.topic(), record.partition()),
                                new OffsetAndMetadata(record.offset() + 1));
                        replayed++;
                    }
                }
            }
            if (!dryRun && !offsets.isEmpty()) {
                consumer.commitSync(offsets);
            }
        } catch (IllegalArgumentException error) {
            throw error;
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("DLT replay was interrupted", error);
        } catch (Exception error) {
            throw new IllegalStateException("DLT replay failed: " + error.getMessage(), error);
        }

        return new DltReplayResult(request.dltTopic(), request.originalTopic(), dryRun,
                previews.size(), replayed, previews);
    }

    private void validate(DltReplayRequest request) {
        if (request == null || request.dltTopic() == null || request.dltTopic().isBlank()
                || request.originalTopic() == null || request.originalTopic().isBlank()) {
            throw new IllegalArgumentException("DLT topic and original topic are required");
        }
        String dltTopic = request.dltTopic();
        if (!(dltTopic.endsWith("-dlt") || dltTopic.endsWith(".dlt") || dltTopic.endsWith(".DLT"))) {
            throw new IllegalArgumentException("Only DLT topics can be replayed");
        }
        if (dltTopic.equals(request.originalTopic())
                || request.originalTopic().endsWith("-dlt")
                || request.originalTopic().endsWith(".dlt")
                || request.originalTopic().endsWith(".DLT")) {
            throw new IllegalArgumentException("Original topic cannot be a DLT topic");
        }
        int maxRecords = request.maxRecords() == null ? DEFAULT_MAX_RECORDS : request.maxRecords();
        if (maxRecords < 1 || maxRecords > MAX_RECORDS) {
            throw new IllegalArgumentException("maxRecords must be between 1 and " + MAX_RECORDS);
        }
    }

    private void replayRecord(ConsumerRecord<String, String> record, String originalTopic) throws Exception {
        RecordHeaders headers = new RecordHeaders();
        for (Header header : record.headers()) {
            if (!header.key().startsWith("kafka_dlt-")) {
                headers.add(header.key(), header.value());
            }
        }
        Long originalTimestamp = parseLongHeader(record, ORIGINAL_TIMESTAMP_HEADER);
        Integer originalPartition = parseIntegerHeader(record, ORIGINAL_PARTITION_HEADER);
        ProducerRecord<String, String> replay = new ProducerRecord<>(
                originalTopic, originalPartition, originalTimestamp, record.key(), record.value(), headers);
        kafkaTemplate.send(replay).get(10, TimeUnit.SECONDS);
    }

    private DltReplayRecord preview(ConsumerRecord<String, String> record) {
        return new DltReplayRecord(record.partition(), record.offset(), record.key(),
                record.value() == null ? 0 : record.value().length(),
                payloadHash(record.value()), headerNames(record));
    }

    private String headerValue(ConsumerRecord<String, String> record, String name) {
        Header header = record.headers().lastHeader(name);
        return header == null ? null : new String(header.value(), StandardCharsets.UTF_8);
    }

    private Long parseLongHeader(ConsumerRecord<String, String> record, String name) {
        Header header = record.headers().lastHeader(name);
        if (header == null || header.value() == null || header.value().length == 0) {
            return null;
        }
        if (header.value().length == Long.BYTES) {
            return ByteBuffer.wrap(header.value()).getLong();
        }
        String value = new String(header.value(), StandardCharsets.UTF_8);
        try {
            return Long.parseLong(value);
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
        String value = new String(header.value(), StandardCharsets.UTF_8);
        try {
            return Integer.parseInt(value);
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
}

