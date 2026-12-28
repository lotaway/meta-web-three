package com.metawebthree.aiwarehouse.infrastructure.client;

import java.util.HashMap;
import java.util.Map;

public class AIRequest {
    private final String capabilityId;
    private final String payload;
    private final Map<String, String> headers = new HashMap<>();

    public AIRequest(String capabilityId, String payload) {
        this.capabilityId = capabilityId;
        this.payload = payload;
    }

    public String getCapabilityId() { return capabilityId; }
    public String getPayload() { return payload; }
    public Map<String, String> getHeaders() { return headers; }
    public void addHeader(String key, String value) { headers.put(key, value); }
}
