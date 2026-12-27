package com.metawebthree.mes.domain.repository.scada;

import com.metawebthree.mes.domain.entity.scada.TelemetryFailure;
import java.util.List;
import java.util.Optional;

public interface TelemetryFailureRepository {
    void save(TelemetryFailure failure);
    List<TelemetryFailure> findOpen(int limit);
    Optional<TelemetryFailure> findOpenById(Long id);
    boolean resolve(Long id, String resolvedBy, String resolutionNote);
}
