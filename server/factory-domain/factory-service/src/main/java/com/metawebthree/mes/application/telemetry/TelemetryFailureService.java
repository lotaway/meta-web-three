package com.metawebthree.mes.application.telemetry;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.conditions.update.LambdaUpdateWrapper;
import com.metawebthree.mes.application.telemetry.port.TelemetryFailureRecorder;
import com.metawebthree.mes.infrastructure.persistence.dataobject.ScadaTelemetryFailureDO;
import com.metawebthree.mes.infrastructure.persistence.mapper.ScadaTelemetryFailureMapper;
import org.springframework.stereotype.Service;

import java.time.LocalDateTime;
import java.util.List;

@Service
public class TelemetryFailureService implements TelemetryFailureRecorder {

    private static final String STATUS_OPEN = "OPEN";
    private static final String STATUS_RESOLVED = "RESOLVED";

    private final ScadaTelemetryFailureMapper mapper;

    public TelemetryFailureService(ScadaTelemetryFailureMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public void record(String sourceName, String topic, String payload, String pointPayload,
                       String failureStage, Throwable error) {
        ScadaTelemetryFailureDO failure = new ScadaTelemetryFailureDO();
        failure.setSourceName(sourceName);
        failure.setTopic(topic);
        failure.setPayload(payload);
        failure.setPointPayload(pointPayload);
        failure.setFailureStage(failureStage);
        failure.setErrorMessage(formatError(error));
        failure.setStatus(STATUS_OPEN);
        failure.setReceivedAt(LocalDateTime.now());
        if (mapper.insert(failure) != 1) {
            throw new IllegalStateException("Failed to persist telemetry failure event");
        }
    }

    public List<ScadaTelemetryFailureDO> findOpen(int limit) {
        int boundedLimit = Math.max(1, Math.min(limit, 200));
        LambdaQueryWrapper<ScadaTelemetryFailureDO> query = new LambdaQueryWrapper<>();
        query.eq(ScadaTelemetryFailureDO::getStatus, STATUS_OPEN)
            .orderByAsc(ScadaTelemetryFailureDO::getReceivedAt)
            .last("LIMIT " + boundedLimit);
        return mapper.selectList(query);
    }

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

    private String formatError(Throwable error) {
        if (error == null) return "Unknown telemetry failure";
        String message = error.getClass().getSimpleName() + ": " + error.getMessage();
        return message.substring(0, Math.min(message.length(), 2000));
    }
}
