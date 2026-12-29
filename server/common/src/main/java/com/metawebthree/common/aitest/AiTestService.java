package com.metawebthree.common.aitest;

import com.metawebthree.common.trace.BottleneckAnalysis;
import com.metawebthree.common.trace.DistributedTraceService;
import com.metawebthree.common.trace.RootCauseAnalysis;
import com.metawebthree.common.trace.TraceRecord;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

@ConditionalOnMissingBean(AiTestService.class)
@ConditionalOnProperty(prefix = "meta.common.features.ai-test", name = "enabled", havingValue = "true")
public class AiTestService {
    
    private final DistributedTraceService traceService;
    
    private final Map<String, ServicePerformanceHistory> performanceHistory = new ConcurrentHashMap<>();
    private final AtomicLong scenarioCounter = new AtomicLong(0);
    private final AiTestScenarioFactory scenarioFactory = new AiTestScenarioFactory(performanceHistory, scenarioCounter);
    private final AtomicLong suggestionCounter = new AtomicLong(0);
    private final AiOptimizationAdvisor optimizationAdvisor = new AiOptimizationAdvisor(suggestionCounter);
    private final TestFlowMarkdownFormatter markdownFormatter = new TestFlowMarkdownFormatter();
    private final AtomicLong diagnosisCounter = new AtomicLong(0);
    private final AiDiagnosisAdvisor diagnosisAdvisor = new AiDiagnosisAdvisor();

    public AiTestService(DistributedTraceService traceService) {
        this.traceService = traceService;
    }

    public List<TestScenario> generatePerformanceTestScenarios(String targetService, String category) {
        return scenarioFactory.generatePerformanceTestScenarios(targetService, category);
    }

    public AiDiagnosisResult performAiDiagnosis(String traceId) {
        AiDiagnosisResult result = createDiagnosisResult(traceId);
        List<TraceRecord> records = traceService.getTraceRecords(traceId);
        if (records.isEmpty()) return markMissingTrace(result);
        RootCauseAnalysis rootCause = traceService.performRootCauseAnalysis(traceId);
        BottleneckAnalysis bottleneck = traceService.analyzeBottlenecks(traceId);
        populateDiagnosis(result, records, rootCause, bottleneck);
        return result;
    }

    private AiDiagnosisResult createDiagnosisResult(String traceId) {
        AiDiagnosisResult result = new AiDiagnosisResult();
        result.setDiagnosisId("DG-" + diagnosisCounter.incrementAndGet());
        result.setTraceId(traceId);
        return result;
    }

    private AiDiagnosisResult markMissingTrace(AiDiagnosisResult result) {
        result.setDiagnosisSuccessful(false);
        result.setRootCauseSummary("No trace data available for diagnosis");
        return result;
    }

    private void populateDiagnosis(
            AiDiagnosisResult result,
            List<TraceRecord> records,
            RootCauseAnalysis rootCause,
            BottleneckAnalysis bottleneck) {
        result.setDiagnosisSuccessful(true);
        result.setAffectedService(rootCause.getRootCauseService());
        result.setAffectedMethod(rootCause.getRootCauseMethod());
        String rootCauseType = diagnosisAdvisor.classifyRootCause(records, rootCause);
        result.setRootCauseType(rootCauseType);
        setRootCauseSummary(result, rootCause);
        result.setEvidenceChain(diagnosisAdvisor.buildEvidenceChain(records, bottleneck));
        result.setRemediationSteps(diagnosisAdvisor.generateRemediationSteps(rootCauseType));
        result.setSimilarHistoricalIncidents(diagnosisAdvisor.findSimilarIncidents(performanceHistory.values()));
        result.setConfidenceScore(diagnosisAdvisor.calculateConfidenceScore(records, rootCause));
    }

    private void setRootCauseSummary(AiDiagnosisResult result, RootCauseAnalysis rootCause) {
        if (!rootCause.isRootCauseFound()) {
            result.setRootCauseSummary("No significant performance issues found in this trace");
            return;
        }
        result.setRootCauseSummary(String.format(
                "Root cause: %s in %s.%s — %s (impact: %.1f%%)",
                rootCause.getRootCauseType(),
                rootCause.getRootCauseService(),
                rootCause.getRootCauseMethod(),
                rootCause.getRootCauseDetail(),
                rootCause.getImpactPercentage()));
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
        public volatile long totalCalls;
        public volatile long totalDurationMs;
        public volatile long maxResponseMs;
        public volatile long avgResponseMs;
        public volatile long errorCount;
        public volatile double errorRate;
        
        public ServicePerformanceHistory(String serviceName) {
            this.serviceName = serviceName;
        }
        
        public synchronized void record(long durationMs, boolean isError) {
            if (durationMs < 0) throw new IllegalArgumentException("durationMs must not be negative");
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
