package com.metawebthree.mes.domain.service.scada;

import com.metawebthree.mes.domain.entity.scada.TelemetryRecord;

import java.time.LocalDateTime;
import java.util.List;

/**
 * Outbound port for long-term telemetry storage. The domain depends only on
 * this abstraction; concrete time-series backends (InfluxDB, etc.) implement
 * it in the infrastructure layer.
 */
public interface TelemetryStore {

    void write(TelemetryRecord record);

    List<TelemetryRecord> queryRange(String equipmentCode, LocalDateTime start, LocalDateTime end);
}
