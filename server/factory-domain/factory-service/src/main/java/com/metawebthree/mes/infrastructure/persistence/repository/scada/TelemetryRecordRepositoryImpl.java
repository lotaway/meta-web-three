package com.metawebthree.mes.infrastructure.persistence.repository.scada;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.mes.domain.entity.scada.TelemetryMetric;
import com.metawebthree.mes.domain.entity.scada.TelemetryRecord;
import com.metawebthree.mes.domain.repository.scada.TelemetryRecordRepository;
import com.metawebthree.mes.infrastructure.persistence.dataobject.ScadaTelemetryRecordDO;
import com.metawebthree.mes.infrastructure.persistence.mapper.ScadaTelemetryRecordMapper;
import org.springframework.stereotype.Repository;
import org.springframework.dao.DuplicateKeyException;

import java.time.LocalDateTime;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.stream.Collectors;

@Repository
public class TelemetryRecordRepositoryImpl implements TelemetryRecordRepository {

    private final ScadaTelemetryRecordMapper mapper;
    private final ObjectMapper objectMapper;

    public TelemetryRecordRepositoryImpl(ScadaTelemetryRecordMapper mapper, ObjectMapper objectMapper) {
        this.mapper = mapper;
        this.objectMapper = objectMapper;
    }

    @Override
    public Optional<TelemetryRecord> findById(Long id) {
        return Optional.ofNullable(mapper.selectById(id)).map(this::toEntity);
    }

    @Override
    public List<TelemetryRecord> findByEquipmentCode(String equipmentCode) {
        LambdaQueryWrapper<ScadaTelemetryRecordDO> w = new LambdaQueryWrapper<>();
        w.eq(ScadaTelemetryRecordDO::getEquipmentCode, equipmentCode)
            .orderByDesc(ScadaTelemetryRecordDO::getCollectTime);
        return mapper.selectList(w).stream().map(this::toEntity).collect(Collectors.toList());
    }

    @Override
    public List<TelemetryRecord> findByEquipmentCodeAndTimeRange(String equipmentCode, LocalDateTime start, LocalDateTime end) {
        LambdaQueryWrapper<ScadaTelemetryRecordDO> w = new LambdaQueryWrapper<>();
        w.eq(ScadaTelemetryRecordDO::getEquipmentCode, equipmentCode)
            .between(ScadaTelemetryRecordDO::getCollectTime, start, end)
            .orderByDesc(ScadaTelemetryRecordDO::getCollectTime);
        return mapper.selectList(w).stream().map(this::toEntity).collect(Collectors.toList());
    }

    @Override
    public List<TelemetryRecord> findByTopic(String topic) {
        LambdaQueryWrapper<ScadaTelemetryRecordDO> w = new LambdaQueryWrapper<>();
        w.eq(ScadaTelemetryRecordDO::getTopic, topic)
            .orderByDesc(ScadaTelemetryRecordDO::getCollectTime);
        return mapper.selectList(w).stream().map(this::toEntity).collect(Collectors.toList());
    }

    @Override
    public List<TelemetryRecord> findAllByTimeRange(LocalDateTime start, LocalDateTime end) {
        LambdaQueryWrapper<ScadaTelemetryRecordDO> w = new LambdaQueryWrapper<>();
        w.between(ScadaTelemetryRecordDO::getCollectTime, start, end)
            .orderByDesc(ScadaTelemetryRecordDO::getCollectTime);
        return mapper.selectList(w).stream().map(this::toEntity).collect(Collectors.toList());
    }

    @Override
    public TelemetryRecord save(TelemetryRecord entity) {
        ScadaTelemetryRecordDO doObj = toDO(entity);
        if (entity.getEventId() != null && !entity.getEventId().isBlank()) {
            ScadaTelemetryRecordDO existing = findByEventId(entity.getEventId());
            if (existing != null) return reuseExisting(doObj, existing);
        }
        if (doObj.getId() == null) {
            try {
                mapper.insert(doObj);
            } catch (DuplicateKeyException e) {
                if (entity.getEventId() != null && !entity.getEventId().isBlank()) {
                    ScadaTelemetryRecordDO existing = findByEventId(entity.getEventId());
                    if (existing != null) return reuseExisting(doObj, existing);
                }
                throw e;
            }
            entity.setId(doObj.getId());
        } else {
            mapper.updateById(doObj);
        }
        return entity;
    }

    private ScadaTelemetryRecordDO findByEventId(String eventId) {
        LambdaQueryWrapper<ScadaTelemetryRecordDO> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(ScadaTelemetryRecordDO::getEventId, eventId);
        return mapper.selectOne(wrapper);
    }

    private TelemetryRecord reuseExisting(ScadaTelemetryRecordDO incoming, ScadaTelemetryRecordDO existing) {
        boolean sameEvent = Objects.equals(incoming.getEventId(), existing.getEventId())
            && Objects.equals(incoming.getEquipmentCode(), existing.getEquipmentCode())
            && Objects.equals(incoming.getTopic(), existing.getTopic())
            && Objects.equals(incoming.getCollectTime(), existing.getCollectTime())
            && Objects.equals(incoming.getPayload(), existing.getPayload());
        if (!sameEvent) {
            throw new IllegalStateException("Telemetry event ID was reused with different content: "
                + incoming.getEventId());
        }
        return toEntity(existing);
    }

    @Override
    public void deleteById(Long id) {
        mapper.deleteById(id);
    }

    private TelemetryRecord toEntity(ScadaTelemetryRecordDO doObj) {
        TelemetryRecord entity = new TelemetryRecord();
        entity.setId(doObj.getId());
        entity.setEquipmentCode(doObj.getEquipmentCode());
        entity.setEventId(doObj.getEventId());
        entity.setTopic(doObj.getTopic());
        entity.setCollectTime(doObj.getCollectTime());
        entity.setCreatedAt(doObj.getCreatedAt());
        if (doObj.getPayload() != null) {
            try {
                List<TelemetryMetric> metrics = objectMapper.readValue(doObj.getPayload(),
                    objectMapper.getTypeFactory().constructCollectionType(List.class, TelemetryMetric.class));
                entity.setMetrics(metrics);
            } catch (JsonProcessingException e) {
                throw new IllegalStateException("Failed to deserialize telemetry metrics for record " + doObj.getId(), e);
            }
        }
        return entity;
    }

    private ScadaTelemetryRecordDO toDO(TelemetryRecord entity) {
        ScadaTelemetryRecordDO doObj = new ScadaTelemetryRecordDO();
        doObj.setId(entity.getId());
        doObj.setEquipmentCode(entity.getEquipmentCode());
        doObj.setEventId(entity.getEventId());
        doObj.setTopic(entity.getTopic());
        doObj.setCollectTime(entity.getCollectTime());
        doObj.setCreatedAt(entity.getCreatedAt());
        if (entity.getMetrics() != null) {
            try {
                doObj.setPayload(objectMapper.writeValueAsString(entity.getMetrics()));
            } catch (JsonProcessingException e) {
                throw new IllegalStateException("Failed to serialize telemetry metrics for equipment " + entity.getEquipmentCode(), e);
            }
        }
        return doObj;
    }
}
