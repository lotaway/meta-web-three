package com.metawebthree.common.aitest;

import com.metawebthree.common.trace.BottleneckAnalysis;
import com.metawebthree.common.trace.DistributedTraceService;
import com.metawebthree.common.trace.RootCauseAnalysis;
import com.metawebthree.common.trace.TraceRecord;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

@ConditionalOnMissingBean(AiTestService.class)
@ConditionalOnProperty(prefix = "meta.common.features.ai-test", name = "enabled", havingValue = "true")
public class AiTestService {
    
    @Autowired
    private DistributedTraceService traceService;
    
    private final Map<String, ServicePerformanceHistory> performanceHistory = new ConcurrentHashMap<>();
    private final AtomicLong scenarioCounter = new AtomicLong(0);
    private final AiTestScenarioFactory scenarioFactory = new AiTestScenarioFactory(performanceHistory, scenarioCounter);
    private final AtomicLong suggestionCounter = new AtomicLong(0);
    private final AiOptimizationAdvisor optimizationAdvisor = new AiOptimizationAdvisor(suggestionCounter);
    private final TestFlowMarkdownFormatter markdownFormatter = new TestFlowMarkdownFormatter();
    private final AtomicLong diagnosisCounter = new AtomicLong(0);
    private final AiDiagnosisAdvisor diagnosisAdvisor = new AiDiagnosisAdvisor();

    public List<TestScenario> generatePerformanceTestScenarios(String targetService, String category) {
        return scenarioFactory.generatePerformanceTestScenarios(targetService, category);
    }

    public AiDiagnosisResult performAiDiagnosis(String traceId) {
        AiDiagnosisResult result = new AiDiagnosisResult();
        result.setDiagnosisId("DG-" + diagnosisCounter.incrementAndGet());
        result.setTraceId(traceId);
        
        List<TraceRecord> records = traceService.getTraceRecords(traceId);
        RootCauseAnalysis rootCause = traceService.performRootCauseAnalysis(traceId);
        BottleneckAnalysis bottleneck = traceService.analyzeBottlenecks(traceId);
        
        if (records.isEmpty()) {
            result.setDiagnosisSuccessful(false);
            result.setRootCauseSummary("No trace data available for diagnosis");
            return result;
        }
        
        result.setDiagnosisSuccessful(true);
        result.setAffectedService(rootCause.getRootCauseService());
        result.setAffectedMethod(rootCause.getRootCauseMethod());
        
        String rootCauseType = diagnosisAdvisor.classifyRootCause(records, rootCause);
        result.setRootCauseType(rootCauseType);
        
        if (rootCause.isRootCauseFound()) {
            result.setRootCauseSummary(String.format(
                "Root cause: %s in %s.%s — %s (impact: %.1f%%)",
                rootCause.getRootCauseType(),
                rootCause.getRootCauseService(),
                rootCause.getRootCauseMethod(),
                rootCause.getRootCauseDetail(),
                rootCause.getImpactPercentage()
            ));
        } else {
            result.setRootCauseSummary("No significant performance issues found in this trace");
        }
        
        List<String> evidence = new ArrayList<>();
        evidence.add(String.format("Trace contains %d spans, total duration: %dms",
                records.size(), bottleneck.getTotalDurationMs()));
        
        if (bottleneck.isBottleneckDetected()) {
            evidence.add(String.format("Bottleneck: %s.%s (%.1f%% of total time)",
                    bottleneck.getBottleneckService(), bottleneck.getBottleneckMethod(),
                    bottleneck.getBottleneckPercentage()));
        }
        
        long errorCount = records.stream().filter(r -> "ERROR".equals(r.getStatus())).count();
        if (errorCount > 0) {
            evidence.add(String.format("%d error spans detected in trace", errorCount));
        }
        
        long slowCount = records.stream().filter(r -> r.getDurationMs() != null && r.getDurationMs() > 3000).count();
        if (slowCount > 0) {
            evidence.add(String.format("%d slow spans (>3s) detected", slowCount));
        }
        result.setEvidenceChain(evidence);
        
        result.setRemediationSteps(diagnosisAdvisor.generateRemediationSteps(rootCauseType, rootCause));
        
        result.setSimilarHistoricalIncidents(diagnosisAdvisor.findSimilarIncidents(performanceHistory.values()));
        
        result.setConfidenceScore(diagnosisAdvisor.calculateConfidenceScore(records, rootCause));
        
        return result;
    }


    




    public List<OptimizationSuggestion> generateOptimizationSuggestions(String targetService) {
        return optimizationAdvisor.generateOptimizationSuggestions(targetService, performanceHistory.values());
    }

    public String generateNaturalLanguageTestFlow(TestScenario scenario) {
        return markdownFormatter.format(scenario);
    }

    public void recordServicePerformance(String serviceName, long durationMs, boolean isError) {
        ServicePerformanceHistory history = performanceHistory.computeIfAbsent(
                serviceName, ServicePerformanceHistory::new);
        history.record(durationMs, isError);
    }

    public ServicePerformanceHistory getPerformanceHistory(String serviceName) {
        return performanceHistory.get(serviceName);
    }

    public static class ServicePerformanceHistory {
        public final String serviceName;
        public long totalCalls;
        public long totalDurationMs;
        public long maxResponseMs;
        public long avgResponseMs;
        public long errorCount;
        public double errorRate;
        
        public ServicePerformanceHistory(String serviceName) {
            this.serviceName = serviceName;
        }
        
        public void record(long durationMs, boolean isError) {
            totalCalls++;
            totalDurationMs += durationMs;
            if (durationMs > maxResponseMs) {
                maxResponseMs = durationMs;
            }
            avgResponseMs = totalDurationMs / totalCalls;
            if (isError) errorCount++;
            errorRate = totalCalls > 0 ? (double) errorCount / totalCalls * 100.0 : 0.0;
        }
    }
}
