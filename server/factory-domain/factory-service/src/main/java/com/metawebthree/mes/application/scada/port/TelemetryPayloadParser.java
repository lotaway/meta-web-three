package com.metawebthree.mes.application.scada.port;

import java.util.Map;

public interface TelemetryPayloadParser {
    Map<String, Object> parse(String payload);
}
