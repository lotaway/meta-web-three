package com.metawebthree.mes.application.telemetry;

import com.metawebthree.mes.application.telemetry.port.TelemetryFailureRecorder;
import com.metawebthree.mes.domain.entity.scada.TelemetryFailure;
import com.metawebthree.mes.domain.repository.scada.TelemetryFailureRepository;
import org.springframework.stereotype.Service;

import java.time.LocalDateTime;
import java.util.List;

@Service
public class TelemetryFailureService implements TelemetryFailureRecorder {

    private static final String STATUS_OPEN = "OPEN";

    private final TelemetryFailureRepository repository;

    public TelemetryFailureService(TelemetryFailureRepository repository) {
        this.repository = repository;
    }

    @Override
    public void record(String sourceName, String topic, String payload, String pointPayload,
                       String failureStage, Throwable error) {
        TelemetryFailure failure = new TelemetryFailure();
        failure.setSourceName(sourceName);
        failure.setTopic(topic);
        failure.setPayload(payload);
        failure.setPointPayload(pointPayload);
        failure.setFailureStage(failureStage);
        failure.setErrorMessage(formatError(error));
        failure.setStatus(STATUS_OPEN);
        failure.setReceivedAt(LocalDateTime.now());
        repository.save(failure);
    }

    public List<TelemetryFailure> findOpen(int limit) {
        return repository.findOpen(limit);
    }

    public boolean resolve(Long id, String resolvedBy, String resolutionNote) {
        return repository.resolve(id, resolvedBy, resolutionNote);
    }

    private String formatError(Throwable error) {
        if (error == null) return "Unknown telemetry failure";
        String message = error.getClass().getSimpleName() + ": " + error.getMessage();
        return message.substring(0, Math.min(message.length(), 2000));
    }
}
