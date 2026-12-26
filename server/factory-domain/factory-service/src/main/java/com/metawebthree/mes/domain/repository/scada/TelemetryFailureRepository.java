package com.metawebthree.mes.domain.repository.scada;

import com.metawebthree.mes.domain.entity.scada.TelemetryFailure;
import java.util.List;

public interface TelemetryFailureRepository {
    void save(TelemetryFailure failure);
    List<TelemetryFailure> findOpen(int limit);
    boolean resolve(Long id, String resolvedBy, String resolutionNote);
}
