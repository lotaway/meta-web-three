package com.metawebthree.common.trace;

final class ServiceCallStats {

    final String sourceService;
    final String targetService;
    private int callCount;
    private long totalDurationMs;
    private int errorCount;

    ServiceCallStats(String sourceService, String targetService) {
        this.sourceService = sourceService;
        this.targetService = targetService;
    }

    synchronized void incrementCalls() {
        callCount++;
    }

    synchronized void incrementErrors() {
        errorCount++;
    }

    synchronized void recordDuration(long durationMs) {
        totalDurationMs += durationMs;
    }

    synchronized ServiceEdge toEdge() {
        ServiceEdge edge = new ServiceEdge(sourceService, targetService);
        edge.setCallCount(callCount);
        edge.setTotalDurationMs(totalDurationMs);
        edge.setAvgDurationMs(callCount > 0 ? totalDurationMs / callCount : 0);
        edge.setErrorCount(errorCount);
        return edge;
    }
}
