package com.metawebthree.common.aitest;

import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

final class AiOptimizationAdvisor {

    private final AtomicLong suggestionCounter;

    AiOptimizationAdvisor(AtomicLong suggestionCounter) {
        this.suggestionCounter = suggestionCounter;
    }

    List<OptimizationSuggestion> generateOptimizationSuggestions(
            String targetService,
            Collection<AiTestService.ServicePerformanceHistory> histories) {
        List<OptimizationSuggestion> suggestions = new ArrayList<>();
        histories.stream()
                .filter(history -> targetService == null || targetService.isEmpty()
                        || targetService.equals(history.serviceName))
                .forEach(history -> addHistorySuggestions(suggestions, history));
        if (suggestions.isEmpty()) addDefaultSuggestion(suggestions, targetService);
        return suggestions;
    }

    private void addHistorySuggestions(
            List<OptimizationSuggestion> suggestions,
            AiTestService.ServicePerformanceHistory history) {
        addPerformanceSuggestion(suggestions, history);
        addReliabilitySuggestion(suggestions, history);
        addLatencySuggestion(suggestions, history);
    }

    private void addPerformanceSuggestion(
            List<OptimizationSuggestion> suggestions,
            AiTestService.ServicePerformanceHistory history) {
        if (history.avgResponseMs <= 1000) return;
        suggestions.add(createSuggestion("PERFORMANCE", "HIGH",
                "Optimize " + history.serviceName + " response time",
                String.format("%s avg response time is %dms, exceeding 1s threshold",
                        history.serviceName, history.avgResponseMs),
                "Current avg: " + history.avgResponseMs + "ms",
                "Add caching, optimize queries, or scale horizontally",
                "Expected 30-50% response time reduction", history.serviceName, 0.8));
    }

    private void addReliabilitySuggestion(
            List<OptimizationSuggestion> suggestions,
            AiTestService.ServicePerformanceHistory history) {
        if (history.errorRate <= 2.0) return;
        suggestions.add(createSuggestion("RELIABILITY", "CRITICAL",
                "Reduce " + history.serviceName + " error rate",
                String.format("%s error rate is %.1f%%, exceeding 2%% threshold",
                        history.serviceName, history.errorRate),
                String.format("Current error rate: %.1f%%", history.errorRate),
                "Add error handling, retry logic, and circuit breakers",
                "Expected error rate reduction to <1%", history.serviceName, 0.9));
    }

    private void addLatencySuggestion(
            List<OptimizationSuggestion> suggestions,
            AiTestService.ServicePerformanceHistory history) {
        if (history.maxResponseMs <= 5000) return;
        suggestions.add(createSuggestion("PERFORMANCE", "MEDIUM",
                "Investigate " + history.serviceName + " worst-case latency",
                String.format("%s max response time is %dms (>5s)",
                        history.serviceName, history.maxResponseMs),
                "Max response: " + history.maxResponseMs + "ms",
                "Profile slow methods, add timeout policies",
                "Expected max response reduction to <3s", history.serviceName, 0.7));
    }

    private void addDefaultSuggestion(List<OptimizationSuggestion> suggestions, String targetService) {
        suggestions.add(createSuggestion("SCALABILITY", "LOW",
                "Consider implementing auto-scaling policies",
                "No critical performance issues detected, but proactive scaling recommended",
                "Current: manual scaling",
                "Implement HPA/VPA based on CPU/memory/custom metrics",
                "Better resource utilization and cost optimization",
                targetService == null ? "all" : targetService, 0.5));
    }

    private OptimizationSuggestion createSuggestion(
            String category,
            String severity,
            String title,
            String description,
            String currentBehavior,
            String suggestedChange,
            String expectedImprovement,
            String targetService,
            double confidence) {
        OptimizationSuggestion suggestion = new OptimizationSuggestion();
        applySuggestionDetails(suggestion, category, severity, title, description,
                currentBehavior, suggestedChange, expectedImprovement, targetService, confidence);
        return suggestion;
    }

    private void applySuggestionDetails(
            OptimizationSuggestion suggestion,
            String category,
            String severity,
            String title,
            String description,
            String currentBehavior,
            String suggestedChange,
            String expectedImprovement,
            String targetService,
            double confidence) {
        suggestion.setSuggestionId("OS-" + suggestionCounter.incrementAndGet());
        suggestion.setCategory(category);
        suggestion.setSeverity(severity);
        suggestion.setTitle(title);
        suggestion.setDescription(description);
        suggestion.setCurrentBehavior(currentBehavior);
        suggestion.setSuggestedChange(suggestedChange);
        suggestion.setExpectedImprovement(expectedImprovement);
        suggestion.setTargetService(targetService);
        suggestion.setTargetMethod(null);
        suggestion.setConfidenceScore(confidence);
    }
}
