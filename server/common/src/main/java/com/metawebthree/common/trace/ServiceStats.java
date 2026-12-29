package com.metawebthree.common.trace;

final class ServiceStats {

    private final String serviceName;
    private int callCount;
    private long totalDurationMs;
    private long maxDurationMs;
    private int errorCount;

    ServiceStats(String serviceName) {
        this.serviceName = serviceName;
    }

    synchronized void incrementCalls() {
        callCount++;
    }

    synchronized void incrementErrors() {
        errorCount++;
    }

    synchronized void recordDuration(long durationMs) {
        totalDurationMs += durationMs;
        maxDurationMs = Math.max(maxDurationMs, durationMs);
    }

    synchronized ServiceNode toNode() {
        ServiceNode node = new ServiceNode(serviceName);
        node.setCallCount(callCount);
        node.setTotalDurationMs(totalDurationMs);
        node.setMaxDurationMs(maxDurationMs);
        node.setAvgDurationMs(callCount > 0 ? totalDurationMs / callCount : 0);
        node.setErrorCount(errorCount);
        return node;
    }
}
