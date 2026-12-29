package com.metawebthree.common.aitest;

import com.metawebthree.common.trace.RootCauseAnalysis;
import com.metawebthree.common.trace.TraceRecord;

import java.util.ArrayList;
import java.util.Collection;
import java.util.List;

final class AiDiagnosisAdvisor {

    String classifyRootCause(List<TraceRecord> records, RootCauseAnalysis rootCause) {
        if (!rootCause.isRootCauseFound()) return "UNKNOWN";
        
        long errorCount = records.stream().filter(r -> "ERROR".equals(r.getStatus())).count();
        if (errorCount > 2) return "CASCADE_FAILURE";
        
        if (rootCause.getImpactPercentage() > 60) return "SLOW_QUERY";
        
        long slowCount = records.stream().filter(r -> r.getDurationMs() != null && r.getDurationMs() > 3000).count();
        if (slowCount > 2) return "RESOURCE_EXHAUSTION";
        
        return "ERROR".equals(rootCause.getRootCauseType()) ? "CONFIGURATION_ERROR" : "NETWORK_ISSUE";
    }
    
    List<String> generateRemediationSteps(String rootCauseType, RootCauseAnalysis rootCause) {
        List<String> steps = new ArrayList<>();
        
        switch (rootCauseType) {
            case "SLOW_QUERY":
                steps.add("1. Analyze the slow method's database queries for missing indexes");
                steps.add("2. Enable query logging and review execution plans");
                steps.add("3. Consider adding caching (Redis) for frequently accessed data");
                steps.add("4. Review if batch processing can replace individual queries");
                break;
            case "CASCADE_FAILURE":
                steps.add("1. Add circuit breakers (Resilience4j) to prevent cascade failures");
                steps.add("2. Implement timeout policies for inter-service calls");
                steps.add("3. Add fallback methods for critical service dependencies");
                steps.add("4. Review and adjust retry policies to avoid retry storms");
                break;
            case "RESOURCE_EXHAUSTION":
                steps.add("1. Check service resource usage (CPU, memory, connections)");
                steps.add("2. Review thread pool and connection pool configurations");
                steps.add("3. Consider horizontal scaling for the affected service");
                steps.add("4. Implement rate limiting to protect against traffic spikes");
                break;
            case "CONFIGURATION_ERROR":
                steps.add("1. Review service configuration and environment variables");
                steps.add("2. Check database connection strings and credentials");
                steps.add("3. Verify service discovery registration");
                steps.add("4. Review recent configuration changes");
                break;
            case "NETWORK_ISSUE":
                steps.add("1. Check network connectivity between services");
                steps.add("2. Review DNS resolution and load balancer health");
                steps.add("3. Check for network latency between service nodes");
                steps.add("4. Verify firewall and security group settings");
                break;
            default:
                steps.add("1. Collect more diagnostic data (logs, metrics, traces)");
                steps.add("2. Monitor the service for recurring patterns");
        }
        
        return steps;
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
