package com.metawebthree.mes.application.telemetry.port;

public interface TelemetryFailureRecorder {
    void record(String sourceName, String topic, String payload, String pointPayload,
                String failureStage, Throwable error);
}
