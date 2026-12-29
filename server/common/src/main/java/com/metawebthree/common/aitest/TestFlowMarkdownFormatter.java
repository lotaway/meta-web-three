package com.metawebthree.common.aitest;

final class TestFlowMarkdownFormatter {

    String format(TestScenario scenario) {
    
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
}
