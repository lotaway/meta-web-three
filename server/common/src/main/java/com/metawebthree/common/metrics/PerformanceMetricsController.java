package com.metawebthree.common.metrics;

import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.HashMap;
import java.util.Map;

@RestController
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@ConditionalOnMissingBean(PerformanceMetricsController.class)
@ConditionalOnProperty(prefix = "meta.common.features.metrics", name = "enabled", havingValue = "true")
@RequestMapping("/metrics/performance")
public class PerformanceMetricsController {

    @Autowired
    private PerformanceMetricsService metricsService;

    @GetMapping("/avg-time")
    public ResponseEntity<?> getAverageExecutionTime(
            @RequestParam("service") String serviceName,
            @RequestParam("method") String methodName) {
        Map<String, Object> result = new HashMap<>();
        result.put("service", serviceName);
        result.put("method", methodName);
        result.put("averageExecutionTimeMs", metricsService.getAverageExecutionTime(serviceName, methodName));
        return ResponseEntity.ok(result);
    }

    @GetMapping("/error-rate")
    public ResponseEntity<?> getErrorRate(
            @RequestParam("service") String serviceName,
            @RequestParam("method") String methodName) {
        Map<String, Object> result = new HashMap<>();
        result.put("service", serviceName);
        result.put("method", methodName);
        result.put("errorRatePercent", metricsService.getErrorRate(serviceName, methodName));
        return ResponseEntity.ok(result);
    }

    @GetMapping("/summary")
    public ResponseEntity<?> getPerformanceSummary(@RequestParam("service") String serviceName) {
        double requestCount = metricsService.getRequestCount(serviceName);
        Map<String, Object> summary = new HashMap<>();
        summary.put("service", serviceName);
        summary.put("requestCount", requestCount);
        summary.put("averageExecutionTimeMs", metricsService.getAverageExecutionTime(serviceName));
        summary.put("errorRatePercent", metricsService.getErrorRate(serviceName));
        summary.put("status", requestCount > 0 ? "available" : "no_data");
        return ResponseEntity.ok(summary);
    }
}
