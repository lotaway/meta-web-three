package com.metawebthree.common.governance;

import io.github.resilience4j.circuitbreaker.CircuitBreaker;
import io.github.resilience4j.circuitbreaker.CircuitBreakerRegistry;
import io.github.resilience4j.ratelimiter.RateLimiter;
import io.github.resilience4j.ratelimiter.RateLimiterRegistry;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.boot.actuate.health.Health;
import org.springframework.boot.actuate.health.HealthIndicator;
import org.springframework.boot.actuate.health.Status;

import java.util.HashMap;
import java.util.Map;
import java.util.Optional;

@Slf4j
@RequiredArgsConstructor
public class ServiceGovernanceHealthIndicator implements HealthIndicator {

    private final CircuitBreakerRegistry circuitBreakerRegistry;
    private final RateLimiterRegistry rateLimiterRegistry;

    @Override
    public Health health() {
        Map<String, String> circuitBreakers = checkCircuitBreakers();
        Map<String, String> rateLimiters = checkRateLimiters();
        return buildHealth(circuitBreakers, rateLimiters);
    }

    private Health buildHealth(Map<String, String> circuitBreakers, Map<String, String> rateLimiters) {
        Map<String, Object> details = Map.of(
                "circuitBreakers", circuitBreakers,
                "rateLimiters", rateLimiters);
        boolean degraded = circuitBreakers.values().stream().anyMatch("OPEN"::equals);
        if (degraded) {
            return Health.status(new Status("DEGRADED", "One or more circuit breakers are open"))
                    .withDetails(details).build();
        }
        return Health.up().withDetails(details).build();
    }

    private Map<String, String> checkCircuitBreakers() {
        Map<String, String> status = new HashMap<>();
        circuitBreakerRegistry.getAllCircuitBreakers()
                .forEach(circuitBreaker -> status.put(circuitBreaker.getName(), circuitBreaker.getState().name()));
        return status;
    }

    private Map<String, String> checkRateLimiters() {
        Map<String, String> status = new HashMap<>();
        rateLimiterRegistry.getAllRateLimiters().forEach(rateLimiter -> recordRateLimiterStatus(status, rateLimiter));
        return status;
    }

    private void recordRateLimiterStatus(Map<String, String> status, RateLimiter rateLimiter) {
        int waitingThreads = rateLimiter.getMetrics().getNumberOfWaitingThreads();
        String state = waitingThreads > 10 ? "PRESSURED" : "NORMAL";
        status.put(rateLimiter.getName(), state);
        if ("PRESSURED".equals(state)) log.warn("RateLimiter '{}' is under pressure: waitingThreads={}",
                rateLimiter.getName(), waitingThreads);
    }

    public Map<String, Object> getCircuitBreakerMetrics(String name) {
        Optional<CircuitBreaker> circuitBreaker = findCircuitBreaker(name);
        return circuitBreaker.map(this::mapCircuitBreakerMetrics)
                .orElseGet(() -> Map.of("error", "CircuitBreaker not found: " + name));
    }

    private Optional<CircuitBreaker> findCircuitBreaker(String name) {
        return circuitBreakerRegistry.getAllCircuitBreakers().stream()
                .filter(circuitBreaker -> circuitBreaker.getName().equals(name))
                .findFirst();
    }

    private Map<String, Object> mapCircuitBreakerMetrics(CircuitBreaker circuitBreaker) {
        CircuitBreaker.Metrics metrics = circuitBreaker.getMetrics();
        return Map.of(
                "name", circuitBreaker.getName(),
                "state", circuitBreaker.getState().name(),
                "failureRate", metrics.getFailureRate(),
                "slowCallRate", metrics.getSlowCallRate(),
                "bufferedCalls", metrics.getNumberOfBufferedCalls(),
                "failedCalls", metrics.getNumberOfFailedCalls(),
                "slowCalls", metrics.getNumberOfSlowCalls(),
                "successfulCalls", metrics.getNumberOfSuccessfulCalls());
    }

    public Map<String, Object> getRateLimiterMetrics(String name) {
        Optional<RateLimiter> rlOpt = rateLimiterRegistry.getAllRateLimiters().stream()
                .filter(rl -> rl.getName().equals(name))
                .findFirst();
        
        if (rlOpt.isEmpty()) {
            return Map.of("error", "RateLimiter not found: " + name);
        }
        
        RateLimiter rl = rlOpt.get();
        RateLimiter.Metrics metrics = rl.getMetrics();
        return Map.of(
                "name", name,
                "availablePermissions", metrics.getAvailablePermissions(),
                "numberOfWaitingThreads", metrics.getNumberOfWaitingThreads()
        );
    }
}
