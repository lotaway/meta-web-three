package com.metawebthree.aiwarehouse.infrastructure.client;

public class AIResponse {
    private final boolean success;
    private final String data;
    private final String error;
    private long executionTimeMs;

    private AIResponse(boolean success, String data, String error, long executionTimeMs) {
        this.success = success;
        this.data = data;
        this.error = error;
        this.executionTimeMs = executionTimeMs;
    }

    public static AIResponse success(String data, long executionTimeMs) {
        return new AIResponse(true, data, null, executionTimeMs);
    }

    public static AIResponse failure(String error, long executionTimeMs) {
        return new AIResponse(false, null, error, executionTimeMs);
    }

    public boolean isSuccess() { return success; }
    public String getData() { return data; }
    public String getError() { return error; }
    public long getExecutionTimeMs() { return executionTimeMs; }
    public void setExecutionTimeMs(long executionTimeMs) { this.executionTimeMs = executionTimeMs; }
}
