package com.metawebthree.common.trace;

import org.apache.skywalking.apm.toolkit.trace.TraceContext;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.slf4j.MDC;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Collectors;
import java.util.stream.Stream;

public class DistributedTraceService {

    private static final Logger logger = LoggerFactory.getLogger(DistributedTraceService.class);
    private final Map<String, TraceRecord> traceRecords = new ConcurrentHashMap<>();
    private final Map<String, ServiceCallStats> serviceCallStats = new ConcurrentHashMap<>();
    private final Map<String, ServiceStats> serviceStats = new ConcurrentHashMap<>();
    private final Map<String, List<String>> traceSpanOrder = new ConcurrentHashMap<>();

    public TraceSpan startSpan(String serviceName, String methodName) {
        return startSpan(serviceName, methodName, null);
    }

    public TraceSpan startSpan(String serviceName, String methodName, String callerService) {
        TraceSpan span = createSpan(getTraceId(), generateSpanId(), serviceName, methodName);
        traceRecords.put(getTraceRecordKey(span), createTraceRecord(span));
        appendSpan(span);
        recordCallerService(callerService, serviceName);
        serviceStats.computeIfAbsent(serviceName, ServiceStats::new).incrementCalls();
        logger.info("Started span: {}.{} [traceId={}, spanId={}]", serviceName, methodName, span.getTraceId(), span.getSpanId());
        return span;
    }

    private TraceSpan createSpan(String traceId, String spanId, String serviceName, String methodName) {
        TraceSpan span = new TraceSpan();
        span.setTraceId(traceId);
        span.setSpanId(spanId);
        span.setServiceName(serviceName);
        span.setMethodName(methodName);
        span.setStartTime(System.currentTimeMillis());
        span.setStatus("STARTED");
        return span;
    }

    private TraceRecord createTraceRecord(TraceSpan span) {
        TraceRecord record = new TraceRecord();
        record.setTraceId(span.getTraceId());
        record.setSpanId(span.getSpanId());
        record.setServiceName(span.getServiceName());
        record.setMethodName(span.getMethodName());
        record.setStartTime(span.getStartTime());
        record.setStatus("STARTED");
        return record;
    }

    private void appendSpan(TraceSpan span) {
        traceSpanOrder.computeIfAbsent(span.getTraceId(), key -> Collections.synchronizedList(new ArrayList<>()))
                .add(span.getSpanId());
    }

    private void recordCallerService(String callerService, String serviceName) {
        if (callerService == null || callerService.equals(serviceName)) return;
        String key = callerService + "->" + serviceName;
        serviceCallStats.computeIfAbsent(key, ignored -> new ServiceCallStats(callerService, serviceName))
                .incrementCalls();
    }

    public void endSpan(TraceSpan span, String status, String errorMessage) {
        long endTime = System.currentTimeMillis();
        long duration = endTime - span.getStartTime();
        updateSpan(span, status, errorMessage, endTime, duration);
        updateTraceRecord(span, status, errorMessage, endTime, duration);
        updateServiceStats(span, status, duration);
        updateServiceCallDuration(span);
        logEndedSpan(span, duration, status);
    }

    private void updateSpan(TraceSpan span, String status, String errorMessage, long endTime, long duration) {
        span.setEndTime(endTime);
        span.setDurationMs(duration);
        span.setStatus(status);
        span.setErrorMessage(errorMessage);
    }

    private void updateTraceRecord(TraceSpan span, String status, String errorMessage, long endTime, long duration) {
        TraceRecord record = traceRecords.get(getTraceRecordKey(span));
        if (record == null) return;
        record.setEndTime(endTime);
        record.setDurationMs(duration);
        record.setStatus(status);
        record.setErrorMessage(errorMessage);
    }

    private void updateServiceStats(TraceSpan span, String status, long duration) {
        ServiceStats stats = serviceStats.get(span.getServiceName());
        if (stats == null) return;
        stats.recordDuration(duration);
        if ("ERROR".equals(status)) stats.incrementErrors();
    }

    private void logEndedSpan(TraceSpan span, long duration, String status) {
        logger.info("Ended span: {}.{} [traceId={}, spanId={}, duration={}ms, status={}]",
                span.getServiceName(), span.getMethodName(), span.getTraceId(), span.getSpanId(), duration, status);
        if (duration > 3000) logSlowSpan(span, duration);
    }

    private void logSlowSpan(TraceSpan span, long duration) {
        logger.warn("Slow span detected: {}.{} [traceId={}, duration={}ms]",
                span.getServiceName(), span.getMethodName(), span.getTraceId(), duration);
    }

    private void updateServiceCallDuration(TraceSpan span) {
        List<String> spanOrder = traceSpanOrder.get(span.getTraceId());
        if (spanOrder == null) return;
        String previousSpanId = getPreviousSpanId(spanOrder, span.getSpanId());
        if (previousSpanId == null) return;
        updatePreviousServiceCall(span, previousSpanId);
    }

    private String getPreviousSpanId(List<String> spanOrder, String spanId) {
        synchronized (spanOrder) {
            int index = spanOrder.indexOf(spanId);
            return index <= 0 ? null : spanOrder.get(index - 1);
        }
    }

    private void updatePreviousServiceCall(TraceSpan span, String previousSpanId) {
        TraceRecord previousRecord = traceRecords.get(span.getTraceId() + ":" + previousSpanId);
        if (previousRecord == null || previousRecord.getServiceName().equals(span.getServiceName())) return;
        String key = previousRecord.getServiceName() + "->" + span.getServiceName();
        ServiceCallStats stats = serviceCallStats.get(key);
        if (stats == null) return;
        stats.recordDuration(span.getDurationMs() == null ? 0 : span.getDurationMs());
        if ("ERROR".equals(span.getStatus())) stats.incrementErrors();
    }

    public String getTraceId() {
        String skywalkingTraceId = getSkyWalkingTraceId();
        if (isUsableTraceId(skywalkingTraceId)) return skywalkingTraceId;
        String mdcTraceId = MDC.get("traceId");
        if (isUsableTraceId(mdcTraceId)) return mdcTraceId;
        return "trace-" + System.currentTimeMillis() + "-" + (int) (Math.random() * 10000);
    }

    private String getSkyWalkingTraceId() {
        try {
            return TraceContext.traceId();
        } catch (RuntimeException e) {
            logger.debug("Failed to read SkyWalking trace ID", e);
            return null;
        }
    }

    private boolean isUsableTraceId(String traceId) {
        return traceId != null && !traceId.isBlank() && !"N/A".equals(traceId);
    }

    private String generateSpanId() {
        return "span-" + System.currentTimeMillis() + "-" + (int) (Math.random() * 10000);
    }

    private String getTraceRecordKey(TraceSpan span) {
        return span.getTraceId() + ":" + span.getSpanId();
    }

    public List<TraceRecord> getTraceRecords(String traceId) {
        return traceRecords.values().stream()
                .filter(record -> record.getTraceId().equals(traceId))
                .sorted(Comparator.comparingLong(TraceRecord::getStartTime))
                .collect(Collectors.toList());
    }

    public List<String> getRecentTraceIds(int limit) {
        return traceRecords.values().stream()
                .map(TraceRecord::getTraceId)
                .distinct()
                .limit(limit)
                .collect(Collectors.toList());
    }

    public List<TraceRecord> getSlowSpans(long minDurationMs) {
        return traceRecords.values().stream()
                .filter(record -> record.getDurationMs() != null && record.getDurationMs() > minDurationMs)
                .sorted(Comparator.comparingLong(TraceRecord::getDurationMs).reversed())
                .collect(Collectors.toList());
    }

    public BottleneckAnalysis analyzeBottlenecks(String traceId) {
        List<TraceRecord> records = getTraceRecords(traceId);
        BottleneckAnalysis analysis = new BottleneckAnalysis();
        analysis.setTraceId(traceId);
        TraceRecord slowestSpan = findSlowestSpan(records);
        long totalDuration = sumDurations(records);
        analysis.setTotalDurationMs(totalDuration);
        analysis.setSlowestSpan(slowestSpan);
        analysis.setSpanCount(records.size());
        applyBottleneck(analysis, slowestSpan, totalDuration);
        return analysis;
    }

    private TraceRecord findSlowestSpan(List<TraceRecord> records) {
        return records.stream()
                .filter(record -> record.getDurationMs() != null)
                .max(Comparator.comparingLong(TraceRecord::getDurationMs))
                .orElse(null);
    }

    private long sumDurations(List<TraceRecord> records) {
        return records.stream()
                .mapToLong(record -> record.getDurationMs() == null ? 0 : record.getDurationMs())
                .sum();
    }

    private void applyBottleneck(BottleneckAnalysis analysis, TraceRecord slowestSpan, long totalDuration) {
        if (slowestSpan == null || totalDuration <= 0) return;
        double percentage = (double) slowestSpan.getDurationMs() / totalDuration * 100;
        if (percentage <= 30) return;
        analysis.setBottleneckDetected(true);
        analysis.setBottleneckService(slowestSpan.getServiceName());
        analysis.setBottleneckMethod(slowestSpan.getMethodName());
        analysis.setBottleneckPercentage(percentage);
    }

    public ServiceTopology buildServiceTopology() {
        Map<String, ServiceNode> nodes = buildServiceNodes();
        ServiceTopology topology = new ServiceTopology();
        topology.setGeneratedAt(System.currentTimeMillis());
        addServiceEdges(topology, nodes);
        topology.setNodes(new ArrayList<>(nodes.values()));
        return topology;
    }

    private Map<String, ServiceNode> buildServiceNodes() {
        Map<String, ServiceNode> nodes = new LinkedHashMap<>();
        serviceStats.forEach((name, stats) -> nodes.put(name, stats.toNode()));
        return nodes;
    }

    private void addServiceEdges(ServiceTopology topology, Map<String, ServiceNode> nodes) {
        for (ServiceCallStats stats : serviceCallStats.values()) {
            topology.addEdge(stats.toEdge());
            addDownstreamService(nodes, stats);
            nodes.computeIfAbsent(stats.targetService, ServiceNode::new);
        }
    }

    private void addDownstreamService(Map<String, ServiceNode> nodes, ServiceCallStats stats) {
        ServiceNode source = nodes.get(stats.sourceService);
        if (source != null) source.addDownstreamService(stats.targetService);
    }

    public RootCauseAnalysis performRootCauseAnalysis(String traceId) {
        List<TraceRecord> records = getTraceRecords(traceId);
        RootCauseAnalysis analysis = createRootCauseAnalysis(traceId, records);
        if (records.isEmpty()) return analysis;
        RootCauseSelection selection = selectRootCause(records);
        if (selection.record() == null) return markNoRootCause(analysis);
        populateRootCause(analysis, selection, records);
        return analysis;
    }

    private RootCauseAnalysis createRootCauseAnalysis(String traceId, List<TraceRecord> records) {
        RootCauseAnalysis analysis = new RootCauseAnalysis();
        analysis.setTraceId(traceId);
        if (records.isEmpty()) {
            analysis.setRootCauseFound(false);
            analysis.setRootCauseDetail("No trace records found for traceId: " + traceId);
        }
        return analysis;
    }

    private RootCauseSelection selectRootCause(List<TraceRecord> records) {
        long totalDuration = calculateTraceDuration(records);
        List<TraceRecord> errorSpans = findErrorSpans(records);
        List<TraceRecord> slowSpans = findSlowSpans(records, totalDuration);
        TraceRecord rootCause = errorSpans.isEmpty()
                ? slowSpans.stream().findFirst().orElse(null)
                : errorSpans.get(0);
        String type = errorSpans.isEmpty() ? "SLOW" : "ERROR";
        return new RootCauseSelection(rootCause, type, errorSpans, slowSpans);
    }

    private long calculateTraceDuration(List<TraceRecord> records) {
        long minStart = records.stream().mapToLong(TraceRecord::getStartTime).min().orElse(0);
        long maxEnd = records.stream()
                .mapToLong(record -> record.getEndTime() == null ? record.getStartTime() : record.getEndTime())
                .max()
                .orElse(minStart);
        return maxEnd - minStart;
    }

    private List<TraceRecord> findErrorSpans(List<TraceRecord> records) {
        return records.stream()
                .filter(record -> "ERROR".equals(record.getStatus()))
                .collect(Collectors.toList());
    }

    private List<TraceRecord> findSlowSpans(List<TraceRecord> records, long totalDuration) {
        return records.stream()
                .filter(record -> record.getDurationMs() != null && totalDuration > 0
                        && (double) record.getDurationMs() / totalDuration > 0.3)
                .sorted(Comparator.comparingLong(TraceRecord::getDurationMs).reversed())
                .collect(Collectors.toList());
    }

    private RootCauseAnalysis markNoRootCause(RootCauseAnalysis analysis) {
        analysis.setRootCauseFound(false);
        analysis.setRootCauseDetail("No significant bottleneck or error found in this trace.");
        return analysis;
    }

    private void populateRootCause(
            RootCauseAnalysis analysis,
            RootCauseSelection selection,
            List<TraceRecord> records) {
        TraceRecord rootCause = selection.record();
        analysis.setRootCauseFound(true);
        analysis.setRootCauseService(rootCause.getServiceName());
        analysis.setRootCauseMethod(rootCause.getMethodName());
        analysis.setRootCauseType(selection.type());
        analysis.setRootCauseDurationMs(rootCause.getDurationMs() == null ? 0 : rootCause.getDurationMs());
        setImpactPercentage(analysis, rootCause, selection.totalDuration());
        analysis.setRootCauseDetail(buildRootCauseDetail(rootCause, selection.type(), analysis.getImpactPercentage()));
        analysis.setAffectedDownstreamServices(findAffectedDownstreamServices(records, rootCause));
        analysis.setSuspectSpans(findSuspectSpans(selection));
        analysis.setDiagnosisSteps(generateDiagnosisSteps(rootCause, selection.type(), records));
    }

    private void setImpactPercentage(RootCauseAnalysis analysis, TraceRecord rootCause, long totalDuration) {
        if (totalDuration <= 0) return;
        long duration = rootCause.getDurationMs() == null ? 0 : rootCause.getDurationMs();
        analysis.setImpactPercentage((double) duration / totalDuration * 100.0);
    }

    private String buildRootCauseDetail(TraceRecord rootCause, String type, double impactPercentage) {
        if ("ERROR".equals(type)) {
            return String.format("Service %s.%s failed with error: %s. This error likely caused cascading failures downstream.",
                    rootCause.getServiceName(), rootCause.getMethodName(), rootCause.getErrorMessage());
        }
        return String.format("Service %s.%s took %dms, accounting for %.1f%% of total trace duration. This is the primary performance bottleneck.",
                rootCause.getServiceName(), rootCause.getMethodName(),
                rootCause.getDurationMs() == null ? 0 : rootCause.getDurationMs(), impactPercentage);
    }

    private List<String> findAffectedDownstreamServices(List<TraceRecord> records, TraceRecord rootCause) {
        int rootIndex = records.indexOf(rootCause);
        if (rootIndex < 0) return List.of();
        List<String> affected = new ArrayList<>();
        for (int index = rootIndex + 1; index < records.size(); index++) {
            String serviceName = records.get(index).getServiceName();
            if (!affected.contains(serviceName)) affected.add(serviceName);
        }
        return affected;
    }

    private List<TraceRecord> findSuspectSpans(RootCauseSelection selection) {
        return Stream.concat(selection.errorSpans().stream(), selection.slowSpans().stream())
                .distinct()
                .collect(Collectors.toList());
    }

    private List<String> generateDiagnosisSteps(TraceRecord rootCause, String type, List<TraceRecord> allRecords) {
        List<String> steps = new ArrayList<>();
        steps.add(String.format("1. Root cause identified: %s.%s (%s)",
                rootCause.getServiceName(), rootCause.getMethodName(), type));
        addSpecificDiagnosisSteps(steps, rootCause, type);
        addDiagnosisWarnings(steps, allRecords);
        return steps;
    }

    private void addSpecificDiagnosisSteps(List<String> steps, TraceRecord rootCause, String type) {
        if ("ERROR".equals(type)) {
            addErrorDiagnosisSteps(steps, rootCause);
            return;
        }
        addSlowDiagnosisSteps(steps, rootCause);
    }

    private void addErrorDiagnosisSteps(List<String> steps, TraceRecord rootCause) {
        steps.add("2. Check error logs for " + rootCause.getServiceName() + " service");
        steps.add("3. Verify if the error is caused by downstream dependency failure");
        steps.add("4. Check if retry logic is properly configured for this call");
        steps.add("5. Consider adding circuit breaker to prevent cascading failures");
    }

    private void addSlowDiagnosisSteps(List<String> steps, TraceRecord rootCause) {
        steps.add("2. Check if " + rootCause.getServiceName() + " is experiencing high load");
        steps.add("3. Review database queries and external API calls in " + rootCause.getMethodName());
        steps.add("4. Check if caching can be applied to reduce latency");
        steps.add("5. Consider async processing for non-critical operations");
    }

    private void addDiagnosisWarnings(List<String> steps, List<TraceRecord> records) {
        addErrorWarning(steps, records);
        addSlowWarning(steps, records);
    }

    private void addErrorWarning(List<String> steps, List<TraceRecord> records) {
        long count = records.stream().filter(record -> "ERROR".equals(record.getStatus())).count();
        if (count > 1) steps.add(String.format("6. WARNING: %d errors detected in trace - possible cascade failure", count));
    }

    private void addSlowWarning(List<String> steps, List<TraceRecord> records) {
        long count = records.stream()
                .filter(record -> record.getDurationMs() != null && record.getDurationMs() > 3000)
                .count();
        if (count > 1) steps.add(String.format("7. WARNING: %d slow spans detected - systemic latency issue", count));
    }

    public void cleanupOldTraces() {
        removeOldTraceRecords();
        clearOldSpanOrders();
    }

    private void removeOldTraceRecords() {
        if (traceRecords.size() <= 10000) return;
        List<String> keys = traceRecords.entrySet().stream()
                .sorted(Comparator.comparingLong(entry -> entry.getValue().getStartTime()))
                .limit(2000)
                .map(Map.Entry::getKey)
                .collect(Collectors.toList());
        keys.forEach(traceRecords::remove);
    }

    private void clearOldSpanOrders() {
        if (traceSpanOrder.size() > 5000) traceSpanOrder.clear();
    }

    private record RootCauseSelection(
            TraceRecord record,
            String type,
            List<TraceRecord> errorSpans,
            List<TraceRecord> slowSpans) {
        private long totalDuration() {
            return calculateTraceDuration(errorSpans, slowSpans);
        }
    }

    private static long calculateTraceDuration(List<TraceRecord> errorSpans, List<TraceRecord> slowSpans) {
        return Stream.concat(errorSpans.stream(), slowSpans.stream())
                .mapToLong(record -> record.getEndTime() == null ? record.getStartTime() : record.getEndTime())
                .max()
                .orElse(0);
    }

    private static class ServiceCallStats {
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

    private static class ServiceStats {
        final String serviceName;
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
}
