package com.metawebthree.common.metrics;

import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;

import com.metawebthree.common.alert.AlertService;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.springframework.beans.factory.annotation.Autowired;

@Aspect
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
public class PerformanceMetricsAspect {
    
    @Autowired
    private PerformanceMetricsService metricsService;
    
    @Autowired(required = false)
    private AlertService alertService;

    @Around("(@within(org.springframework.stereotype.Service) || @within(org.apache.dubbo.config.annotation.DubboService)) && !within(com.metawebthree.common..*)")
    public Object monitorPerformance(ProceedingJoinPoint joinPoint) throws Throwable {
        String className = joinPoint.getTarget().getClass().getSimpleName();
        String methodName = joinPoint.getSignature().getName();
        long startTime = System.currentTimeMillis();
        metricsService.recordRequest(className, methodName);
        try {
            Object result = joinPoint.proceed();
            recordSuccess(className, methodName, System.currentTimeMillis() - startTime);
            return result;
        } catch (Exception e) {
            recordFailure(className, methodName, System.currentTimeMillis() - startTime, e);
            throw e;
        }
    }

    private void recordSuccess(String className, String methodName, long duration) {
        metricsService.recordExecutionTime(className, methodName, duration);
        metricsService.recordSuccess(className, methodName);
        alertSlowMethod(className, methodName, duration);
    }

    private void recordFailure(String className, String methodName, long duration, Exception error) {
        metricsService.recordExecutionTime(className, methodName, duration);
        metricsService.recordError(className, methodName, error.getClass().getSimpleName());
        if (alertService != null) alertService.recordException(className, methodName, error);
    }

    private void alertSlowMethod(String className, String methodName, long duration) {
        if (alertService == null || duration <= 3000) return;
        alertService.triggerAlert("SLOW_METHOD",
                String.format("Method %s.%s executed in %d ms", className, methodName, duration));
    }

}
