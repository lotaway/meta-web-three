package com.metawebthree.common.aitest;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

final class AiTestScenarioFactory {

    private static final Map<String, List<ServiceEndpoint>> SERVICE_ENDPOINTS = createServiceEndpoints();

    private final Map<String, AiTestService.ServicePerformanceHistory> performanceHistory;
    private final AtomicLong scenarioCounter;

    AiTestScenarioFactory(
            Map<String, AiTestService.ServicePerformanceHistory> performanceHistory,
            AtomicLong scenarioCounter) {
        this.performanceHistory = performanceHistory;
        this.scenarioCounter = scenarioCounter;
    }

    private static Map<String, List<ServiceEndpoint>> createServiceEndpoints() {
        Map<String, List<ServiceEndpoint>> endpoints = new LinkedHashMap<>();
        addOrderEndpoints(endpoints);
        addProductEndpoints(endpoints);
        addUserEndpoints(endpoints);
        addPaymentEndpoints(endpoints);
        addInventoryEndpoints(endpoints);
        return Collections.unmodifiableMap(endpoints);
    }

    private static void addOrderEndpoints(Map<String, List<ServiceEndpoint>> endpoints) {
        endpoints.put("order-service", Arrays.asList(
                new ServiceEndpoint("/order/create", "POST", "Create a new order"),
                new ServiceEndpoint("/order/{id}", "GET", "Get order details"),
                new ServiceEndpoint("/order/list", "GET", "List orders"),
                new ServiceEndpoint("/order/{id}/close", "POST", "Close an order"),
                new ServiceEndpoint("/order/{id}/pay", "POST", "Pay for an order")));
    }

    private static void addProductEndpoints(Map<String, List<ServiceEndpoint>> endpoints) {
        endpoints.put("product-service", Arrays.asList(
                new ServiceEndpoint("/product/{id}", "GET", "Get product details"),
                new ServiceEndpoint("/product/list", "GET", "List products"),
                new ServiceEndpoint("/product/search", "GET", "Search products"),
                new ServiceEndpoint("/product/create", "POST", "Create a product")));
    }

    private static void addUserEndpoints(Map<String, List<ServiceEndpoint>> endpoints) {
        endpoints.put("user-service", Arrays.asList(
                new ServiceEndpoint("/user/{id}", "GET", "Get user info"),
                new ServiceEndpoint("/user/register", "POST", "Register user"),
                new ServiceEndpoint("/user/login", "POST", "User login"),
                new ServiceEndpoint("/user/{id}/profile", "PUT", "Update profile")));
    }

    private static void addPaymentEndpoints(Map<String, List<ServiceEndpoint>> endpoints) {
        endpoints.put("payment-service", Arrays.asList(
                new ServiceEndpoint("/payment/create", "POST", "Create payment"),
                new ServiceEndpoint("/payment/{id}", "GET", "Get payment status"),
                new ServiceEndpoint("/payment/refund", "POST", "Refund payment")));
    }

    private static void addInventoryEndpoints(Map<String, List<ServiceEndpoint>> endpoints) {
        endpoints.put("inventory-service", Arrays.asList(
                new ServiceEndpoint("/inventory/{productId}", "GET", "Get inventory"),
                new ServiceEndpoint("/inventory/deduct", "POST", "Deduct inventory"),
                new ServiceEndpoint("/inventory/restock", "POST", "Restock inventory")));
    }

    List<TestScenario> generatePerformanceTestScenarios(String targetService, String category) {
        List<TestScenario> scenarios = new ArrayList<>();
        String normalizedService = normalizeTargetService(targetService);
        String normalizedCategory = normalizeCategory(category);
        if (normalizedService == null) {
            SERVICE_ENDPOINTS.keySet().forEach(service ->
                    scenarios.addAll(generateScenariosForService(service, normalizedCategory)));
            return scenarios;
        }
        scenarios.addAll(generateScenariosForService(normalizedService, normalizedCategory));
        return scenarios;
    }

    private String normalizeTargetService(String targetService) {
        if (targetService == null || targetService.isBlank()) return null;
        String normalized = targetService.trim().toLowerCase(Locale.ROOT);
        return "all".equals(normalized) ? null : normalized;
    }

    private String normalizeCategory(String category) {
        return category == null || category.isBlank() ? null : category.trim().toUpperCase(Locale.ROOT);
    }

    private List<TestScenario> generateScenariosForService(String serviceName, String category) {
        List<ServiceEndpoint> endpoints = SERVICE_ENDPOINTS.get(serviceName);
        if (endpoints == null) return List.of();
        AiTestService.ServicePerformanceHistory history = performanceHistory.get(serviceName);
        List<TestScenario> scenarios = new ArrayList<>();
        addScenario(scenarios, category, "PERFORMANCE", () -> generateCrudPerformanceScenario(serviceName, endpoints, history));
        addScenario(scenarios, category, "STRESS", () -> generateStressTestScenario(serviceName, endpoints));
        addScenario(scenarios, category, "RELIABILITY", () -> generateReliabilityScenario(serviceName, endpoints));
        addScenario(scenarios, category, "FUNCTIONAL", () -> generateCrossServiceScenario(serviceName));
        return scenarios;
    }

    private void addScenario(
            List<TestScenario> scenarios,
            String requestedCategory,
            String category,
            java.util.function.Supplier<TestScenario> factory) {
        if (requestedCategory == null || category.equals(requestedCategory)) scenarios.add(factory.get());
    }

    private TestScenario generateCrudPerformanceScenario(
            String serviceName,
            List<ServiceEndpoint> endpoints,
            AiTestService.ServicePerformanceHistory history) {
        TestScenario scenario = createScenario(serviceName, "CRUD Performance Test",
                "Performance test for " + serviceName + " basic CRUD operations", "PERFORMANCE",
                determinePriority(history));
        addCrudSteps(scenario, endpoints, history);
        applyCrudExpectation(scenario, history);
        return scenario;
    }

    private void addCrudSteps(
            TestScenario scenario,
            List<ServiceEndpoint> endpoints,
            AiTestService.ServicePerformanceHistory history) {
        long maxDuration = history == null ? 1000 : Math.max(history.avgResponseMs * 3, 1000);
        for (int index = 0; index < endpoints.size(); index++) {
            ServiceEndpoint endpoint = endpoints.get(index);
            scenario.getSteps().add(createStep(index + 1, endpoint.description, endpoint.path, endpoint.method, maxDuration));
        }
    }

    private void applyCrudExpectation(
            TestScenario scenario,
            AiTestService.ServicePerformanceHistory history) {
        PerformanceExpectation expectation = new PerformanceExpectation();
        expectation.setMaxResponseTimeMs(history == null ? 3000 : Math.max(history.maxResponseMs * 2, 3000));
        expectation.setAvgResponseTimeMs(history == null ? 500 : Math.max(history.avgResponseMs * 2, 500));
        expectation.setMaxErrorRatePercent(1.0);
        expectation.setMinThroughputRps(100);
        expectation.setMaxP99LatencyMs(history == null ? 2000 : Math.max(history.avgResponseMs * 5, 2000));
        scenario.setPerformanceExpectation(expectation);
    }

    private TestScenario generateStressTestScenario(String serviceName, List<ServiceEndpoint> endpoints) {
        TestScenario scenario = createScenario(serviceName, "Stress Test",
                "Stress test for " + serviceName + " under high concurrent load", "STRESS", "HIGH");
        ServiceEndpoint endpoint = selectCriticalEndpoint(endpoints);
        scenario.getSteps().add(createStep(1, "Concurrent load test: " + endpoint.description,
                endpoint.path, endpoint.method, 5000));
        addStressPrerequisites(scenario, serviceName);
        applyStressExpectation(scenario);
        return scenario;
    }

    private ServiceEndpoint selectCriticalEndpoint(List<ServiceEndpoint> endpoints) {
        return endpoints.stream().filter(endpoint -> "POST".equals(endpoint.method))
                .findFirst().orElse(endpoints.get(0));
    }

    private void addStressPrerequisites(TestScenario scenario, String serviceName) {
        scenario.getPrerequisites().add("Ensure " + serviceName + " is running and healthy");
        scenario.getPrerequisites().add("Configure load generator for 100-500 concurrent users");
        scenario.getPrerequisites().add("Monitor system resources during test");
    }

    private void applyStressExpectation(TestScenario scenario) {
        PerformanceExpectation expectation = new PerformanceExpectation();
        expectation.setMaxResponseTimeMs(5000);
        expectation.setAvgResponseTimeMs(1000);
        expectation.setMaxErrorRatePercent(5.0);
        expectation.setMinThroughputRps(50);
        expectation.setMaxP99LatencyMs(3000);
        scenario.setPerformanceExpectation(expectation);
    }

    private TestScenario generateReliabilityScenario(String serviceName, List<ServiceEndpoint> endpoints) {
        TestScenario scenario = createScenario(serviceName, "Reliability Test",
                "Test " + serviceName + " error handling and recovery", "RELIABILITY", "HIGH");
        addReliabilitySteps(scenario, serviceName, endpoints.get(0));
        applyReliabilityExpectation(scenario);
        return scenario;
    }

    private void addReliabilitySteps(TestScenario scenario, String serviceName, ServiceEndpoint endpoint) {
        TestStep invalid = createStep(1, "Send invalid input to " + serviceName, endpoint.path, endpoint.method, 500);
        invalid.setRequestBody("{\"invalid\": \"data\"}");
        invalid.setExpectedStatus("400");
        scenario.getSteps().add(invalid);
        ServiceEndpoint recoveryEndpoint = selectReadEndpoint(SERVICE_ENDPOINTS.get(serviceName));
        scenario.getSteps().add(createStep(2, "Verify service remains available after invalid input",
                recoveryEndpoint.path, recoveryEndpoint.method, 1000));
    }

    private ServiceEndpoint selectReadEndpoint(List<ServiceEndpoint> endpoints) {
        return endpoints.stream()
                .filter(endpoint -> "GET".equals(endpoint.method))
                .findFirst()
                .orElse(endpoints.get(0));
    }

    private void applyReliabilityExpectation(TestScenario scenario) {
        PerformanceExpectation expectation = new PerformanceExpectation();
        expectation.setMaxResponseTimeMs(1000);
        expectation.setMaxErrorRatePercent(0.0);
        scenario.setPerformanceExpectation(expectation);
    }

    private TestScenario generateCrossServiceScenario(String serviceName) {
        TestScenario scenario = createScenario(serviceName, "Cross-Service Chain Test",
                "Test " + serviceName + " in a typical cross-service business flow", "FUNCTIONAL", "MEDIUM");
        addCrossServiceSteps(scenario, serviceName);
        applyCrossServiceExpectation(scenario);
        return scenario;
    }

    private void addCrossServiceSteps(TestScenario scenario, String serviceName) {
        if ("order-service".equals(serviceName)) {
            addOrderFlowSteps(scenario);
            return;
        }
        ServiceEndpoint endpoint = SERVICE_ENDPOINTS.getOrDefault(serviceName, List.of()).get(0);
        scenario.getSteps().add(createStep(1, "Call " + serviceName + " primary endpoint",
                endpoint.path, endpoint.method, 1500));
    }

    private void addOrderFlowSteps(TestScenario scenario) {
        scenario.getSteps().add(createStep(1, "Query product inventory", "/inventory/{productId}", "GET", 1000));
        scenario.getSteps().add(createStep(2, "Get product details", "/product/{id}", "GET", 800));
        scenario.getSteps().add(createStep(3, "Create order", "/order/create", "POST", 2000));
        scenario.getSteps().add(createStep(4, "Process payment", "/payment/create", "POST", 3000));
        scenario.getSteps().add(createStep(5, "Deduct inventory", "/inventory/deduct", "POST", 1000));
    }

    private void applyCrossServiceExpectation(TestScenario scenario) {
        PerformanceExpectation expectation = new PerformanceExpectation();
        expectation.setMaxResponseTimeMs(5000);
        expectation.setAvgResponseTimeMs(1500);
        expectation.setMaxErrorRatePercent(1.0);
        scenario.setPerformanceExpectation(expectation);
    }

    private TestScenario createScenario(
            String serviceName,
            String name,
            String description,
            String category,
            String priority) {
        TestScenario scenario = new TestScenario();
        scenario.setScenarioId("TS-" + scenarioCounter.incrementAndGet());
        scenario.setName(serviceName + " " + name);
        scenario.setDescription(description);
        scenario.setCategory(category);
        scenario.setTargetService(serviceName);
        scenario.setPriority(priority);
        return scenario;
    }

    private TestStep createStep(int order, String action, String endpoint, String method, long maxDurationMs) {
        TestStep step = new TestStep();
        step.setOrder(order);
        step.setAction(action);
        step.setEndpoint(endpoint);
        step.setMethod(method);
        step.setExpectedStatus("200");
        step.setExpectedMaxDurationMs(maxDurationMs);
        return step;
    }

    private String determinePriority(AiTestService.ServicePerformanceHistory history) {
        if (history == null) return "MEDIUM";
        if (history.errorRate > 5.0 || history.avgResponseMs > 2000) return "HIGH";
        if (history.errorRate > 1.0 || history.avgResponseMs > 1000) return "MEDIUM";
        return "LOW";
    }

    private record ServiceEndpoint(String path, String method, String description) {}
}
