package com.metawebthree.common.governance;

import io.github.resilience4j.circuitbreaker.CircuitBreaker;
import io.github.resilience4j.circuitbreaker.CircuitBreakerConfig;
import io.github.resilience4j.circuitbreaker.CircuitBreakerRegistry;
import io.github.resilience4j.ratelimiter.RateLimiter;
import io.github.resilience4j.ratelimiter.RateLimiterRegistry;
import lombok.RequiredArgsConstructor;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.stream.Collectors;
import java.util.stream.StreamSupport;


@RestController
@ConditionalOnClass(name = "io.github.resilience4j.circuitbreaker.CircuitBreakerRegistry")
@ConditionalOnProperty(prefix = "meta.common.features.service-governance", name = "enabled", havingValue = "true")
@ConditionalOnMissingBean(ServiceGovernanceController.class)
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@RequestMapping("/governance")
@RequiredArgsConstructor
public class ServiceGovernanceController {

    private final CircuitBreakerRegistry circuitBreakerRegistry;
    private final RateLimiterRegistry rateLimiterRegistry;
    private final ServiceGovernanceHealthIndicator healthIndicator;

    @GetMapping("/health")
    public ResponseEntity<Map<String, Object>> health() {
        List<Map<String, Object>> circuitBreakers = getCircuitBreakerSummaries();
        List<Map<String, Object>> rateLimiters = getRateLimiterSummaries();
        return ResponseEntity.ok(buildHealthResponse(circuitBreakers, rateLimiters));
    }

    private List<Map<String, Object>> getCircuitBreakerSummaries() {
        return StreamSupport.stream(circuitBreakerRegistry.getAllCircuitBreakers().spliterator(), false)
                .map(this::mapCircuitBreaker)
                .collect(Collectors.toList());
    }

    private List<Map<String, Object>> getRateLimiterSummaries() {
        return StreamSupport.stream(rateLimiterRegistry.getAllRateLimiters().spliterator(), false)
                .map(this::mapRateLimiter)
                .collect(Collectors.toList());
    }

    private Map<String, Object> buildHealthResponse(
            List<Map<String, Object>> circuitBreakers,
            List<Map<String, Object>> rateLimiters) {
        long openCount = countByValue(circuitBreakers, "state", "OPEN");
        long pressuredCount = countByValue(rateLimiters, "status", "PRESSURED");
        Map<String, Object> response = new HashMap<>();
        response.put("status", openCount > 0 ? "DEGRADED" : "UP");
        response.put("circuitBreakers", Map.of(
                "total", circuitBreakers.size(), "open", openCount, "instances", circuitBreakers));
        response.put("rateLimiters", Map.of(
                "total", rateLimiters.size(), "pressured", pressuredCount, "instances", rateLimiters));
        return response;
    }

    private long countByValue(List<Map<String, Object>> items, String key, String expectedValue) {
        return items.stream().filter(item -> expectedValue.equals(item.get(key))).count();
    }

    @GetMapping("/circuit-breakers")
    public ResponseEntity<List<Map<String, Object>>> listCircuitBreakers() {
        List<Map<String, Object>> list = StreamSupport.stream(
                circuitBreakerRegistry.getAllCircuitBreakers().spliterator(), false)
                .map(this::mapCircuitBreaker)
                .collect(Collectors.toList());
        return ResponseEntity.ok(list);
    }

    @GetMapping("/circuit-breakers/{name}")
    public ResponseEntity<Map<String, Object>> getCircuitBreaker(@PathVariable String name) {
        Optional<CircuitBreaker> cbOpt = StreamSupport.stream(
                circuitBreakerRegistry.getAllCircuitBreakers().spliterator(), false)
                .filter(cb -> cb.getName().equals(name))
                .findFirst();
        
        if (cbOpt.isEmpty()) {
            return ResponseEntity.notFound().build();
        }
        return ResponseEntity.ok(mapCircuitBreakerDetails(cbOpt.get()));
    }

    @PostMapping("/circuit-breakers/{name}/open")
    public ResponseEntity<Map<String, Object>> openCircuitBreaker(@PathVariable String name) {
        Optional<CircuitBreaker> cbOpt = StreamSupport.stream(
                circuitBreakerRegistry.getAllCircuitBreakers().spliterator(), false)
                .filter(cb -> cb.getName().equals(name))
                .findFirst();
        
        if (cbOpt.isEmpty()) {
            return ResponseEntity.notFound().build();
        }
        
        CircuitBreaker cb = cbOpt.get();
        cb.transitionToOpenState();
        return ResponseEntity.ok(Map.of(
                "name", name,
                "state", cb.getState().name(),
                "message", "Circuit breaker forced to OPEN state"
        ));
    }

    @PostMapping("/circuit-breakers/{name}/close")
    public ResponseEntity<Map<String, Object>> closeCircuitBreaker(@PathVariable String name) {
        Optional<CircuitBreaker> cbOpt = StreamSupport.stream(
                circuitBreakerRegistry.getAllCircuitBreakers().spliterator(), false)
                .filter(cb -> cb.getName().equals(name))
                .findFirst();
        
        if (cbOpt.isEmpty()) {
            return ResponseEntity.notFound().build();
        }
        
        CircuitBreaker cb = cbOpt.get();
        cb.transitionToClosedState();
        return ResponseEntity.ok(Map.of(
                "name", name,
                "state", cb.getState().name(),
                "message", "Circuit breaker closed"
        ));
    }

    @GetMapping("/rate-limiters")
    public ResponseEntity<List<Map<String, Object>>> listRateLimiters() {
        List<Map<String, Object>> list = StreamSupport.stream(
                rateLimiterRegistry.getAllRateLimiters().spliterator(), false)
                .map(this::mapRateLimiter)
                .collect(Collectors.toList());
        return ResponseEntity.ok(list);
    }

    @GetMapping("/rate-limiters/{name}")
    public ResponseEntity<Map<String, Object>> getRateLimiter(@PathVariable String name) {
        Optional<RateLimiter> rlOpt = StreamSupport.stream(
                rateLimiterRegistry.getAllRateLimiters().spliterator(), false)
                .filter(rl -> rl.getName().equals(name))
                .findFirst();
        
        if (rlOpt.isEmpty()) {
            return ResponseEntity.notFound().build();
        }
        return ResponseEntity.ok(mapRateLimiterDetails(rlOpt.get()));
    }

    private Map<String, Object> mapCircuitBreaker(CircuitBreaker cb) {
        CircuitBreaker.Metrics metrics = cb.getMetrics();
        return Map.of(
                "name", cb.getName(),
                "state", cb.getState().name(),
                "failureRate", metrics.getFailureRate(),
                "slowCallRate", metrics.getSlowCallRate(),
                "bufferedCalls", metrics.getNumberOfBufferedCalls(),
                "failedCalls", metrics.getNumberOfFailedCalls()
        );
    }

    private Map<String, Object> mapCircuitBreakerDetails(CircuitBreaker cb) {
        Map<String, Object> details = new HashMap<>();
        details.put("name", cb.getName());
        details.put("state", cb.getState().name());
        details.put("metrics", mapCircuitBreakerMetrics(cb.getMetrics()));
        details.put("config", mapCircuitBreakerConfig(cb.getCircuitBreakerConfig()));
        return details;
    }

    private Map<String, Object> mapCircuitBreakerMetrics(CircuitBreaker.Metrics metrics) {
        return Map.of(
                "failureRate", metrics.getFailureRate(),
                "slowCallRate", metrics.getSlowCallRate(),
                "bufferedCalls", metrics.getNumberOfBufferedCalls(),
                "failedCalls", metrics.getNumberOfFailedCalls(),
                "slowCalls", metrics.getNumberOfSlowCalls(),
                "successfulCalls", metrics.getNumberOfSuccessfulCalls(),
                "notPermittedCalls", metrics.getNumberOfNotPermittedCalls());
    }

    private Map<String, Object> mapCircuitBreakerConfig(CircuitBreakerConfig config) {
        return Map.of(
                "slidingWindowSize", config.getSlidingWindowSize(),
                "minimumNumberOfCalls", config.getMinimumNumberOfCalls(),
                "failureRateThreshold", config.getFailureRateThreshold(),
                "slowCallDurationThreshold", config.getSlowCallDurationThreshold().toMillis() + "ms");
    }

    private Map<String, Object> mapRateLimiter(RateLimiter rl) {
        RateLimiter.Metrics metrics = rl.getMetrics();
        String status = metrics.getNumberOfWaitingThreads() > 10 ? "PRESSURED" : "NORMAL";
        return Map.of(
                "name", rl.getName(),
                "status", status,
                "availablePermissions", metrics.getAvailablePermissions(),
                "waitingThreads", metrics.getNumberOfWaitingThreads()
        );
    }

    private Map<String, Object> mapRateLimiterDetails(RateLimiter rl) {
        RateLimiter.Metrics metrics = rl.getMetrics();
        Map<String, Object> details = new HashMap<>();
        details.put("name", rl.getName());
        details.put("metrics", Map.of(
                "availablePermissions", metrics.getAvailablePermissions(),
                "numberOfWaitingThreads", metrics.getNumberOfWaitingThreads()
        ));
        details.put("config", Map.of(
                "limitForPeriod", rl.getRateLimiterConfig().getLimitForPeriod(),
                "limitRefreshPeriod", rl.getRateLimiterConfig().getLimitRefreshPeriod().toMillis() + "ms",
                "timeoutDuration", rl.getRateLimiterConfig().getTimeoutDuration().toMillis() + "ms"
        ));
        return details;
    }
}
