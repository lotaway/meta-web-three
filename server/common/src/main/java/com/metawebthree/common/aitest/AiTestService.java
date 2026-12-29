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
        List<OptimizationSuggestion> suggestions = new ArrayList<>();
        
        Collection<ServicePerformanceHistory> histories = targetService != null && !targetService.isEmpty()
                ? Collections.singletonList(performanceHistory.get(targetService))
                : performanceHistory.values();
        
        for (ServicePerformanceHistory history : histories) {
            if (history == null) continue;
            
            if (history.avgResponseMs > 1000) {
                suggestions.add(createSuggestion(
                    history.serviceName, "PERFORMANCE", "HIGH",
                    "Optimize " + history.serviceName + " response time",
                    String.format("%s avg response time is %dms, exceeding 1s threshold",
                            history.serviceName, history.avgResponseMs),
                    "Current avg: " + history.avgResponseMs + "ms",
                    "Add caching, optimize queries, or scale horizontally",
                    "Expected 30-50% response time reduction",
                    history.serviceName, null, 0.8
                ));
            }
            
            if (history.errorRate > 2.0) {
                suggestions.add(createSuggestion(
                    history.serviceName, "RELIABILITY", "CRITICAL",
                    "Reduce " + history.serviceName + " error rate",
                    String.format("%s error rate is %.1f%%, exceeding 2%% threshold",
                            history.serviceName, history.errorRate),
                    "Current error rate: " + String.format("%.1f%%", history.errorRate),
                    "Add error handling, retry logic, and circuit breakers",
                    "Expected error rate reduction to <1%",
                    history.serviceName, null, 0.9
                ));
            }
            
            if (history.maxResponseMs > 5000) {
                suggestions.add(createSuggestion(
                    history.serviceName, "PERFORMANCE", "MEDIUM",
                    "Investigate " + history.serviceName + " worst-case latency",
                    String.format("%s max response time is %dms (>5s)",
                            history.serviceName, history.maxResponseMs),
                    "Max response: " + history.maxResponseMs + "ms",
                    "Profile slow methods, add timeout policies",
                    "Expected max response reduction to <3s",
                    history.serviceName, null, 0.7
                ));
            }
        }
        
        if (suggestions.isEmpty()) {
            suggestions.add(createSuggestion(
                targetService != null ? targetService : "all", "SCALABILITY", "LOW",
                "Consider implementing auto-scaling policies",
                "No critical performance issues detected, but proactive scaling recommended",
                "Current: manual scaling",
                "Implement HPA/VPA based on CPU/memory/custom metrics",
                "Better resource utilization and cost optimization",
                targetService, null, 0.5
            ));
        }
        
        return suggestions;
    }
    
    private OptimizationSuggestion createSuggestion(String id, String category, String severity,
            String title, String description, String currentBehavior, String suggestedChange,
            String expectedImprovement, String targetService, String targetMethod, double confidence) {
        OptimizationSuggestion s = new OptimizationSuggestion();
        s.setSuggestionId("OS-" + suggestionCounter.incrementAndGet());
        s.setCategory(category);
        s.setSeverity(severity);
        s.setTitle(title);
        s.setDescription(description);
        s.setCurrentBehavior(currentBehavior);
        s.setSuggestedChange(suggestedChange);
        s.setExpectedImprovement(expectedImprovement);
        s.setTargetService(targetService);
        s.setTargetMethod(targetMethod);
        s.setConfidenceScore(confidence);
        return s;
    }

    public String generateNaturalLanguageTestFlow(TestScenario scenario) {
        StringBuilder sb = new StringBuilder();
        
        sb.append("# Test Flow: ").append(scenario.getName()).append("\n\n");
        sb.append("## Overview\n");
        sb.append(scenario.getDescription()).append("\n\n");
        sb.append("**Category:** ").append(scenario.getCategory()).append("\n");
        sb.append("**Priority:** ").append(scenario.getPriority()).append("\n");
        sb.append("**Target Service:** ").append(scenario.getTargetService()).append("\n\n");
        
        if (!scenario.getPrerequisites().isEmpty()) {
            sb.append("## Prerequisites\n");
            for (String prereq : scenario.getPrerequisites()) {
                sb.append("- ").append(prereq).append("\n");
            }
            sb.append("\n");
        }
        
        sb.append("## Test Steps\n\n");
        for (TestStep step : scenario.getSteps()) {
            sb.append(String.format("### Step %d: %s\n", step.getOrder(), step.getAction()));
            sb.append(String.format("- Send a **%s** request to `%s`\n", step.getMethod(), step.getEndpoint()));
            if (step.getRequestBody() != null) {
                sb.append(String.format("- Request body: `%s`\n", step.getRequestBody()));
            }
            sb.append(String.format("- Expected HTTP status: **%s**\n", step.getExpectedStatus()));
            sb.append(String.format("- Maximum allowed duration: **%dms**\n\n", step.getExpectedMaxDurationMs()));
        }
        
        if (scenario.getPerformanceExpectation() != null) {
            PerformanceExpectation pe = scenario.getPerformanceExpectation();
            sb.append("## Performance Expectations\n");
            sb.append(String.format("- Maximum response time: **%dms**\n", pe.getMaxResponseTimeMs()));
            sb.append(String.format("- Average response time: **%dms**\n", pe.getAvgResponseTimeMs()));
            sb.append(String.format("- Maximum error rate: **%.1f%%**\n", pe.getMaxErrorRatePercent()));
            sb.append(String.format("- Minimum throughput: **%d req/s**\n", pe.getMinThroughputRps()));
            if (pe.getMaxP99LatencyMs() > 0) {
                sb.append(String.format("- P99 latency threshold: **%dms**\n", pe.getMaxP99LatencyMs()));
            }
        }
        
        return sb.toString();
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


