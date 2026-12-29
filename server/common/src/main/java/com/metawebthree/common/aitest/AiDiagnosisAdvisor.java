package com.metawebthree.common.aitest;

import com.metawebthree.common.trace.BottleneckAnalysis;
import com.metawebthree.common.trace.RootCauseAnalysis;
import com.metawebthree.common.trace.TraceRecord;

import java.util.ArrayList;
import java.util.Collection;
import java.util.List;

final class AiDiagnosisAdvisor {

    String classifyRootCause(List<TraceRecord> records, RootCauseAnalysis rootCause) {
        if (!rootCause.isRootCauseFound()) return "UNKNOWN";
        long errorCount = countErrorSpans(records);
        if (errorCount > 2) return "CASCADE_FAILURE";
        if ("ERROR".equals(rootCause.getRootCauseType())) return "CONFIGURATION_ERROR";
        if (!"SLOW".equals(rootCause.getRootCauseType())) return "UNKNOWN";
        return countSlowSpans(records) > 2 ? "RESOURCE_EXHAUSTION" : "SLOW_QUERY";
    }

    private long countErrorSpans(List<TraceRecord> records) {
        return records.stream().filter(record -> "ERROR".equals(record.getStatus())).count();
    }

    private long countSlowSpans(List<TraceRecord> records) {
        return records.stream()
                .filter(record -> record.getDurationMs() != null && record.getDurationMs() > 3000)
                .count();
    }
    
    List<String> generateRemediationSteps(String rootCauseType) {
        return switch (rootCauseType) {
            case "SLOW_QUERY" -> slowQuerySteps();
            case "CASCADE_FAILURE" -> cascadeFailureSteps();
            case "RESOURCE_EXHAUSTION" -> resourceExhaustionSteps();
            case "CONFIGURATION_ERROR" -> configurationErrorSteps();
            case "NETWORK_ISSUE" -> networkIssueSteps();
            default -> List.of("1. Collect more diagnostic data (logs, metrics, traces)",
                    "2. Monitor the service for recurring patterns");
        };
    }

    private List<String> slowQuerySteps() {
        return List.of("1. Analyze the slow method's database queries for missing indexes",
                "2. Enable query logging and review execution plans",
                "3. Consider adding caching (Redis) for frequently accessed data",
                "4. Review if batch processing can replace individual queries");
    }

    private List<String> cascadeFailureSteps() {
        return List.of("1. Add circuit breakers (Resilience4j) to prevent cascade failures",
                "2. Implement timeout policies for inter-service calls",
                "3. Add fallback methods for critical service dependencies",
                "4. Review and adjust retry policies to avoid retry storms");
    }

    private List<String> resourceExhaustionSteps() {
        return List.of("1. Check service resource usage (CPU, memory, connections)",
                "2. Review thread pool and connection pool configurations",
                "3. Consider horizontal scaling for the affected service",
                "4. Implement rate limiting to protect against traffic spikes");
    }

    private List<String> configurationErrorSteps() {
        return List.of("1. Review service configuration and environment variables",
                "2. Check database connection strings and credentials",
                "3. Verify service discovery registration",
                "4. Review recent configuration changes");
    }

    private List<String> networkIssueSteps() {
        return List.of("1. Check network connectivity between services",
                "2. Review DNS resolution and load balancer health",
                "3. Check for network latency between service nodes",
                "4. Verify firewall and security group settings");
    }

    List<String> findSimilarIncidents(Collection<AiTestService.ServicePerformanceHistory> histories) {
        List<String> incidents = new ArrayList<>();
        
        for (AiTestService.ServicePerformanceHistory hist : histories) {
            if (hist.errorRate > 5.0) {
                incidents.add(String.format("Service %s has high error rate (%.1f%%)", 
                        hist.serviceName, hist.errorRate));
            }
            if (hist.avgResponseMs > 2000) {
                incidents.add(String.format("Service %s has slow avg response (%dms)", 
                        hist.serviceName, hist.avgResponseMs));
            }
        }
        
        return incidents;
    }
    
    double calculateConfidenceScore(List<TraceRecord> records, RootCauseAnalysis rootCause) {
        if (!rootCause.isRootCauseFound()) return 0.3;
        
        double score = 0.5;
        
        score += Math.min(records.size() * 0.05, 0.2);
        
        long errorCount = records.stream().filter(r -> "ERROR".equals(r.getStatus())).count();
        score += Math.min(errorCount * 0.1, 0.15);
        
        if (rootCause.getImpactPercentage() > 50) score += 0.15;
        
        return Math.min(score, 1.0);
    }

    List<String> buildEvidenceChain(List<TraceRecord> records, BottleneckAnalysis bottleneck) {
        List<String> evidence = new ArrayList<>();
        evidence.add(String.format("Trace contains %d spans, total duration: %dms",
                records.size(), bottleneck.getTotalDurationMs()));
        addBottleneckEvidence(evidence, bottleneck);
        addErrorEvidence(evidence, records);
        addSlowEvidence(evidence, records);
        return evidence;
    }

    private void addBottleneckEvidence(List<String> evidence, BottleneckAnalysis bottleneck) {
        if (!bottleneck.isBottleneckDetected()) return;
        evidence.add(String.format("Bottleneck: %s.%s (%.1f%% of total time)",
                bottleneck.getBottleneckService(), bottleneck.getBottleneckMethod(),
                bottleneck.getBottleneckPercentage()));
    }

    private void addErrorEvidence(List<String> evidence, List<TraceRecord> records) {
        long count = records.stream().filter(record -> "ERROR".equals(record.getStatus())).count();
        if (count > 0) evidence.add(String.format("%d error spans detected in trace", count));
    }

    private void addSlowEvidence(List<String> evidence, List<TraceRecord> records) {
        long count = records.stream()
                .filter(record -> record.getDurationMs() != null && record.getDurationMs() > 3000)
                .count();
        if (count > 0) evidence.add(String.format("%d slow spans (>3s) detected", count));
    }

}
