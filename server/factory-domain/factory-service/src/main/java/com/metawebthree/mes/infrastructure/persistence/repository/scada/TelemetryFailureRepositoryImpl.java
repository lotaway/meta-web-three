package com.metawebthree.mes.infrastructure.persistence.repository.scada;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.conditions.update.LambdaUpdateWrapper;
import com.metawebthree.mes.domain.entity.scada.TelemetryFailure;
import com.metawebthree.mes.domain.repository.scada.TelemetryFailureRepository;
import com.metawebthree.mes.infrastructure.persistence.dataobject.ScadaTelemetryFailureDO;
import com.metawebthree.mes.infrastructure.persistence.mapper.ScadaTelemetryFailureMapper;
import org.springframework.stereotype.Repository;

import java.time.LocalDateTime;
import java.util.List;
import java.util.Optional;
import java.util.stream.Collectors;

@Repository
public class TelemetryFailureRepositoryImpl implements TelemetryFailureRepository {

    private static final String STATUS_OPEN = "OPEN";
    private static final String STATUS_RESOLVED = "RESOLVED";

    private final ScadaTelemetryFailureMapper mapper;

    public TelemetryFailureRepositoryImpl(ScadaTelemetryFailureMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public void save(TelemetryFailure failure) {
        ScadaTelemetryFailureDO data = toDataObject(failure);
        if (mapper.insert(data) != 1) {
            throw new IllegalStateException("Failed to persist telemetry failure event");
        }
        failure.setId(data.getId());
    }

    @Override
    public List<TelemetryFailure> findOpen(int limit) {
        int boundedLimit = Math.max(1, Math.min(limit, 200));
        LambdaQueryWrapper<ScadaTelemetryFailureDO> query = new LambdaQueryWrapper<>();
        query.eq(ScadaTelemetryFailureDO::getStatus, STATUS_OPEN)
            .orderByAsc(ScadaTelemetryFailureDO::getReceivedAt)
            .last("LIMIT " + boundedLimit);
        return mapper.selectList(query).stream().map(this::toEntity).collect(Collectors.toList());
    }

    @Override
    public Optional<TelemetryFailure> findOpenById(Long id) {
        LambdaQueryWrapper<ScadaTelemetryFailureDO> query = new LambdaQueryWrapper<>();
        query.eq(ScadaTelemetryFailureDO::getId, id)
            .eq(ScadaTelemetryFailureDO::getStatus, STATUS_OPEN);
        return Optional.ofNullable(mapper.selectOne(query)).map(this::toEntity);
    }

    @Override
    public boolean resolve(Long id, String resolvedBy, String resolutionNote) {
        LambdaUpdateWrapper<ScadaTelemetryFailureDO> update = new LambdaUpdateWrapper<>();
        update.eq(ScadaTelemetryFailureDO::getId, id)
            .eq(ScadaTelemetryFailureDO::getStatus, STATUS_OPEN)
            .set(ScadaTelemetryFailureDO::getStatus, STATUS_RESOLVED)
            .set(ScadaTelemetryFailureDO::getResolvedAt, LocalDateTime.now())
            .set(ScadaTelemetryFailureDO::getResolvedBy, resolvedBy)
            .set(ScadaTelemetryFailureDO::getResolutionNote, resolutionNote);
        return mapper.update(null, update) > 0;
    }

    private TelemetryFailure toEntity(ScadaTelemetryFailureDO data) {
        TelemetryFailure failure = new TelemetryFailure();
        failure.setId(data.getId());
        failure.setSourceName(data.getSourceName());
        failure.setTopic(data.getTopic());
        failure.setPayload(data.getPayload());
        failure.setPointPayload(data.getPointPayload());
        failure.setFailureStage(data.getFailureStage());
        failure.setErrorMessage(data.getErrorMessage());
        failure.setStatus(data.getStatus());
        failure.setReceivedAt(data.getReceivedAt());
        failure.setResolvedAt(data.getResolvedAt());
        failure.setResolvedBy(data.getResolvedBy());
        failure.setResolutionNote(data.getResolutionNote());
        return failure;
    }

    private ScadaTelemetryFailureDO toDataObject(TelemetryFailure failure) {
        ScadaTelemetryFailureDO data = new ScadaTelemetryFailureDO();
        data.setId(failure.getId());
        data.setSourceName(failure.getSourceName());
        data.setTopic(failure.getTopic());
        data.setPayload(failure.getPayload());
        data.setPointPayload(failure.getPointPayload());
        data.setFailureStage(failure.getFailureStage());
        data.setErrorMessage(failure.getErrorMessage());
        data.setStatus(failure.getStatus() != null ? failure.getStatus() : STATUS_OPEN);
        data.setReceivedAt(failure.getReceivedAt());
        data.setResolvedAt(failure.getResolvedAt());
        data.setResolvedBy(failure.getResolvedBy());
        data.setResolutionNote(failure.getResolutionNote());
        return data;
    }
}
