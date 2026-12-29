package com.metawebthree.common.aitest;

import java.util.*;
import java.util.concurrent.atomic.AtomicLong;

final class AiTestScenarioFactory {

    private final Map<String, AiTestService.AiTestService.ServicePerformanceHistory> performanceHistory;
    private final AtomicLong scenarioCounter;

    AiTestScenarioFactory(
            Map<String, AiTestService.AiTestService.ServicePerformanceHistory> performanceHistory,
            AtomicLong scenarioCounter) {
        this.performanceHistory = performanceHistory;
        this.scenarioCounter = scenarioCounter;
    }

    private static final Map<String, List<ServiceEndpoint>> SERVICE_ENDPOINTS = new LinkedHashMap<>();
    
    static {
        SERVICE_ENDPOINTS.put("order-service", Arrays.asList(
            new ServiceEndpoint("order-service", "/order/create", "POST", "Create a new order"),
            new ServiceEndpoint("order-service", "/order/{id}", "GET", "Get order details"),
            new ServiceEndpoint("order-service", "/order/list", "GET", "List orders"),
            new ServiceEndpoint("order-service", "/order/{id}/close", "POST", "Close an order"),
            new ServiceEndpoint("order-service", "/order/{id}/pay", "POST", "Pay for an order")
        ));
        SERVICE_ENDPOINTS.put("product-service", Arrays.asList(
            new ServiceEndpoint("product-service", "/product/{id}", "GET", "Get product details"),
            new ServiceEndpoint("product-service", "/product/list", "GET", "List products"),
            new ServiceEndpoint("product-service", "/product/search", "GET", "Search products"),
            new ServiceEndpoint("product-service", "/product/create", "POST", "Create a product")
        ));
        SERVICE_ENDPOINTS.put("user-service", Arrays.asList(
            new ServiceEndpoint("user-service", "/user/{id}", "GET", "Get user info"),
            new ServiceEndpoint("user-service", "/user/register", "POST", "Register user"),
            new ServiceEndpoint("user-service", "/user/login", "POST", "User login"),
            new ServiceEndpoint("user-service", "/user/{id}/profile", "PUT", "Update profile")
        ));
        SERVICE_ENDPOINTS.put("payment-service", Arrays.asList(
            new ServiceEndpoint("payment-service", "/payment/create", "POST", "Create payment"),
            new ServiceEndpoint("payment-service", "/payment/{id}", "GET", "Get payment status"),
            new ServiceEndpoint("payment-service", "/payment/refund", "POST", "Refund payment")
        ));
        SERVICE_ENDPOINTS.put("inventory-service", Arrays.asList(
            new ServiceEndpoint("inventory-service", "/inventory/{productId}", "GET", "Get inventory"),
            new ServiceEndpoint("inventory-service", "/inventory/deduct", "POST", "Deduct inventory"),
            new ServiceEndpoint("inventory-service", "/inventory/restock", "POST", "Restock inventory")
        ));
    }


    List<TestScenario> generatePerformanceTestScenarios(String targetService, String category) {
        List<TestScenario> scenarios = new ArrayList<>();
        
        if (targetService == null || targetService.isEmpty() || "all".equalsIgnoreCase(targetService)) {
            for (String service : SERVICE_ENDPOINTS.keySet()) {
                scenarios.addAll(generateScenariosForService(service, category));
            }
        } else {
            scenarios.addAll(generateScenariosForService(targetService, category));
        }
        
        return scenarios;
    }

    private List<TestScenario> generateScenariosForService(String serviceName, String category) {
        List<TestScenario> scenarios = new ArrayList<>();
        List<ServiceEndpoint> endpoints = SERVICE_ENDPOINTS.get(serviceName);
        if (endpoints == null) return scenarios;
        
        AiTestService.ServicePerformanceHistory history = performanceHistory.get(serviceName);
        
        if (category == null || "PERFORMANCE".equals(category)) {
            scenarios.add(generateCrudPerformanceScenario(serviceName, endpoints, history));
        }
        
        if (category == null || "STRESS".equals(category)) {
            scenarios.add(generateStressTestScenario(serviceName, endpoints, history));
        }
        
        if (category == null || "RELIABILITY".equals(category)) {
            scenarios.add(generateReliabilityScenario(serviceName, endpoints, history));
        }
        
        if (category == null || "FUNCTIONAL".equals(category)) {
            scenarios.add(generateCrossServiceScenario(serviceName, history));
        }
        
        return scenarios;
    }

    private TestScenario generateCrudPerformanceScenario(String serviceName, List<ServiceEndpoint> endpoints, AiTestService.ServicePerformanceHistory history) {
        TestScenario scenario = new TestScenario();
        scenario.setScenarioId("TS-" + scenarioCounter.incrementAndGet());
        scenario.setName(serviceName + " CRUD Performance Test");
        scenario.setDescription("Performance test for " + serviceName + " basic CRUD operations");
        scenario.setCategory("PERFORMANCE");
        scenario.setTargetService(serviceName);
        scenario.setPriority(determinePriority(history));
        
        int stepOrder = 1;
        for (ServiceEndpoint endpoint : endpoints) {
            TestStep step = new TestStep();
            step.setOrder(stepOrder++);
            step.setAction(endpoint.description);
            step.setEndpoint(endpoint.path);
            step.setMethod(endpoint.method);
            step.setExpectedStatus("200");
            step.setExpectedMaxDurationMs(history != null ? Math.max(history.avgResponseMs * 3, 1000) : 1000);
            scenario.getSteps().add(step);
        }
        
        PerformanceExpectation expectation = new PerformanceExpectation();
        expectation.setMaxResponseTimeMs(history != null ? Math.max(history.maxResponseMs * 2, 3000) : 3000);
        expectation.setAvgResponseTimeMs(history != null ? Math.max(history.avgResponseMs * 2, 500) : 500);
        expectation.setMaxErrorRatePercent(1.0);
        expectation.setMinThroughputRps(100);
        expectation.setMaxP99LatencyMs(history != null ? Math.max(history.avgResponseMs * 5, 2000) : 2000);
        scenario.setPerformanceExpectation(expectation);
        
        return scenario;
    }

    private TestScenario generateStressTestScenario(String serviceName, List<ServiceEndpoint> endpoints, AiTestService.ServicePerformanceHistory history) {
        TestScenario scenario = new TestScenario();
        scenario.setScenarioId("TS-" + scenarioCounter.incrementAndGet());
        scenario.setName(serviceName + " Stress Test");
        scenario.setDescription("Stress test for " + serviceName + " under high concurrent load");
        scenario.setCategory("STRESS");
        scenario.setTargetService(serviceName);
        scenario.setPriority("HIGH");
        
        ServiceEndpoint criticalEndpoint = endpoints.stream()
                .filter(e -> "POST".equals(e.method))
                .findFirst()
                .orElse(endpoints.get(0));
        
        TestStep step = new TestStep();
        step.setOrder(1);
        step.setAction("Concurrent load test: " + criticalEndpoint.description);
        step.setEndpoint(criticalEndpoint.path);
        step.setMethod(criticalEndpoint.method);
        step.setExpectedStatus("200");
        step.setExpectedMaxDurationMs(5000);
        scenario.getSteps().add(step);
        
        scenario.getPrerequisites().add("Ensure " + serviceName + " is running and healthy");
        scenario.getPrerequisites().add("Configure load generator for 100-500 concurrent users");
        scenario.getPrerequisites().add("Monitor system resources during test");
        
        PerformanceExpectation expectation = new PerformanceExpectation();
        expectation.setMaxResponseTimeMs(5000);
        expectation.setAvgResponseTimeMs(1000);
        expectation.setMaxErrorRatePercent(5.0);
        expectation.setMinThroughputRps(50);
        expectation.setMaxP99LatencyMs(3000);
        scenario.setPerformanceExpectation(expectation);
        
        return scenario;
    }

    private TestScenario generateReliabilityScenario(String serviceName, List<ServiceEndpoint> endpoints, AiTestService.ServicePerformanceHistory history) {
        TestScenario scenario = new TestScenario();
        scenario.setScenarioId("TS-" + scenarioCounter.incrementAndGet());
        scenario.setName(serviceName + " Reliability Test");
        scenario.setDescription("Test " + serviceName + " error handling and recovery");
        scenario.setCategory("RELIABILITY");
        scenario.setTargetService(serviceName);
        scenario.setPriority("HIGH");
        
        TestStep invalidInput = new TestStep();
        invalidInput.setOrder(1);
        invalidInput.setAction("Send invalid input to " + serviceName);
        invalidInput.setEndpoint(endpoints.get(0).path);
        invalidInput.setMethod(endpoints.get(0).method);
        invalidInput.setRequestBody("{\"invalid\": \"data\"}");
        invalidInput.setExpectedStatus("400");
        invalidInput.setExpectedMaxDurationMs(500);
        scenario.getSteps().add(invalidInput);
        
        TestStep validRequest = new TestStep();
        validRequest.setOrder(2);
        validRequest.setAction("Verify service recovery after error");
        validRequest.setEndpoint(endpoints.get(0).path);
        validRequest.setMethod("GET");
        validRequest.setExpectedStatus("200");
        validRequest.setExpectedMaxDurationMs(1000);
        scenario.getSteps().add(validRequest);
        
        PerformanceExpectation expectation = new PerformanceExpectation();
        expectation.setMaxResponseTimeMs(1000);
        expectation.setMaxErrorRatePercent(0.0);
        scenario.setPerformanceExpectation(expectation);
        
        return scenario;
    }

    private TestScenario generateCrossServiceScenario(String serviceName, AiTestService.ServicePerformanceHistory history) {
        TestScenario scenario = new TestScenario();
        scenario.setScenarioId("TS-" + scenarioCounter.incrementAndGet());
        scenario.setName(serviceName + " Cross-Service Chain Test");
        scenario.setDescription("Test " + serviceName + " in a typical cross-service business flow");
        scenario.setCategory("FUNCTIONAL");
        scenario.setTargetService(serviceName);
        scenario.setPriority("MEDIUM");
        
        if ("order-service".equals(serviceName)) {
            scenario.getSteps().add(createStep(1, "Query product inventory", "/inventory/{productId}", "GET", 1000));
            scenario.getSteps().add(createStep(2, "Get product details", "/product/{id}", "GET", 800));
            scenario.getSteps().add(createStep(3, "Create order", "/order/create", "POST", 2000));
            scenario.getSteps().add(createStep(4, "Process payment", "/payment/create", "POST", 3000));
            scenario.getSteps().add(createStep(5, "Deduct inventory", "/inventory/deduct", "POST", 1000));
        } else {
            scenario.getSteps().add(createStep(1, "Call " + serviceName + " primary endpoint", 
                    SERVICE_ENDPOINTS.getOrDefault(serviceName, Collections.emptyList())
                            .stream().findFirst().map(e -> e.path).orElse("/" + serviceName + "/list"),
                    "GET", 1500));
        }
        
        PerformanceExpectation expectation = new PerformanceExpectation();
        expectation.setMaxResponseTimeMs(5000);
        expectation.setAvgResponseTimeMs(1500);
        expectation.setMaxErrorRatePercent(1.0);
        scenario.setPerformanceExpectation(expectation);
        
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

    private static class ServiceEndpoint {
        final String serviceName;
        final String path;
        final String method;
        final String description;

        ServiceEndpoint(String serviceName, String path, String method, String description) {
            this.serviceName = serviceName;
            this.path = path;
            this.method = method;
            this.description = description;
        }
    }
}
