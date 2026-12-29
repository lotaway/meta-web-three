package com.metawebthree.common.metrics;

import io.micrometer.core.instrument.Counter;
import io.micrometer.core.instrument.MeterRegistry;
import io.micrometer.core.instrument.Timer;
import org.springframework.beans.factory.annotation.Autowired;

import java.util.Collection;
import java.util.concurrent.TimeUnit;

public class PerformanceMetricsService {

    private static final String METRIC_PREFIX = "metawebthree.service.";

    @Autowired
    private MeterRegistry meterRegistry;

    public void recordExecutionTime(String serviceName, String methodName, long durationMs) {
        Timer.builder(METRIC_PREFIX + "execution.time")
                .tag("service", serviceName)
                .tag("method", methodName)
                .description("Method execution time in milliseconds")
                .register(meterRegistry)
                .record(durationMs, TimeUnit.MILLISECONDS);
    }

    public void recordSuccess(String serviceName, String methodName) {
        Counter.builder(METRIC_PREFIX + "requests.success")
                .tag("service", serviceName)
                .tag("method", methodName)
                .description("Successful request count")
                .register(meterRegistry)
                .increment();
    }

    public void recordError(String serviceName, String methodName, String errorType) {
        Counter.builder(METRIC_PREFIX + "requests.error")
                .tag("service", serviceName)
                .tag("method", methodName)
                .tag("errorType", errorType)
                .description("Failed request count")
                .register(meterRegistry)
                .increment();
    }

    public void recordRequest(String serviceName, String methodName) {
        Counter.builder(METRIC_PREFIX + "requests.total")
                .tag("service", serviceName)
                .tag("method", methodName)
                .description("Total request count")
                .register(meterRegistry)
                .increment();
    }

    public double getAverageExecutionTime(String serviceName, String methodName) {
        Timer timer = meterRegistry.find(METRIC_PREFIX + "execution.time")
                .tags("service", serviceName, "method", methodName)
                .timer();
        return timer == null ? 0.0 : timer.mean(TimeUnit.MILLISECONDS);
    }

    public double getAverageExecutionTime(String serviceName) {
        Collection<Timer> timers = meterRegistry.find(METRIC_PREFIX + "execution.time")
                .tag("service", serviceName)
                .timers();
        double count = timers.stream().mapToDouble(Timer::count).sum();
        if (count == 0) return 0.0;
        double duration = timers.stream()
                .mapToDouble(timer -> timer.totalTime(TimeUnit.MILLISECONDS))
                .sum();
        return duration / count;
    }

    public double getErrorRate(String serviceName, String methodName) {
        double total = countCounters(METRIC_PREFIX + "requests.total", serviceName, methodName);
        double errors = countCounters(METRIC_PREFIX + "requests.error", serviceName, methodName);
        return total == 0 ? 0.0 : errors / total * 100.0;
    }

    public double getErrorRate(String serviceName) {
        double total = countCounters(METRIC_PREFIX + "requests.total", serviceName);
        double errors = countCounters(METRIC_PREFIX + "requests.error", serviceName);
        return total == 0 ? 0.0 : errors / total * 100.0;
    }

    public double getRequestCount(String serviceName) {
        return countCounters(METRIC_PREFIX + "requests.total", serviceName);
    }

    private double countCounters(String metricName, String serviceName, String methodName) {
        return meterRegistry.find(metricName)
                .tags("service", serviceName, "method", methodName)
                .counters()
                .stream()
                .mapToDouble(Counter::count)
                .sum();
    }

    private double countCounters(String metricName, String serviceName) {
        return meterRegistry.find(metricName)
                .tag("service", serviceName)
                .counters()
                .stream()
                .mapToDouble(Counter::count)
                .sum();
    }
}
