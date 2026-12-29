package com.metawebthree.common.aitest;

import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

final class AiOptimizationAdvisor {

    private final AtomicLong suggestionCounter;

    AiOptimizationAdvisor(AtomicLong suggestionCounter) {
        this.suggestionCounter = suggestionCounter;
    }

    List<OptimizationSuggestion> generateOptimizationSuggestions(String targetService) {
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

    private OptimizationSuggestion createSuggestion(String category, String severity,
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
}
