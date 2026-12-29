package com.metawebthree.common.aitest;

final class TestFlowMarkdownFormatter {

    String format(TestScenario scenario) {
        StringBuilder content = new StringBuilder();
        appendOverview(content, scenario);
        appendPrerequisites(content, scenario);
        appendSteps(content, scenario);
        appendPerformanceExpectations(content, scenario);
        return content.toString();
    }

    private void appendOverview(StringBuilder content, TestScenario scenario) {
        content.append("# Test Flow: ").append(scenario.getName()).append("\n\n");
        content.append("## Overview\n").append(scenario.getDescription()).append("\n\n");
        content.append("**Category:** ").append(scenario.getCategory()).append("\n");
        content.append("**Priority:** ").append(scenario.getPriority()).append("\n");
        content.append("**Target Service:** ").append(scenario.getTargetService()).append("\n\n");
    }

    private void appendPrerequisites(StringBuilder content, TestScenario scenario) {
        if (scenario.getPrerequisites().isEmpty()) return;
        content.append("## Prerequisites\n");
        scenario.getPrerequisites().forEach(item -> content.append("- ").append(item).append("\n"));
        content.append("\n");
    }

    private void appendSteps(StringBuilder content, TestScenario scenario) {
        content.append("## Test Steps\n\n");
        scenario.getSteps().forEach(step -> appendStep(content, step));
    }

    private void appendStep(StringBuilder content, TestStep step) {
        content.append(String.format("### Step %d: %s\n", step.getOrder(), step.getAction()));
        content.append(String.format("- Send a **%s** request to `%s`\n", step.getMethod(), step.getEndpoint()));
        if (step.getRequestBody() != null) content.append(String.format("- Request body: `%s`\n", step.getRequestBody()));
        content.append(String.format("- Expected HTTP status: **%s**\n", step.getExpectedStatus()));
        content.append(String.format("- Maximum allowed duration: **%dms**\n\n", step.getExpectedMaxDurationMs()));
    }

    private void appendPerformanceExpectations(StringBuilder content, TestScenario scenario) {
        PerformanceExpectation expectation = scenario.getPerformanceExpectation();
        if (expectation == null) return;
        content.append("## Performance Expectations\n");
        content.append(String.format("- Maximum response time: **%dms**\n", expectation.getMaxResponseTimeMs()));
        content.append(String.format("- Average response time: **%dms**\n", expectation.getAvgResponseTimeMs()));
        content.append(String.format("- Maximum error rate: **%.1f%%**\n", expectation.getMaxErrorRatePercent()));
        content.append(String.format("- Minimum throughput: **%d req/s**\n", expectation.getMinThroughputRps()));
        if (expectation.getMaxP99LatencyMs() > 0) {
            content.append(String.format("- P99 latency threshold: **%dms**\n", expectation.getMaxP99LatencyMs()));
        }
    }
}
