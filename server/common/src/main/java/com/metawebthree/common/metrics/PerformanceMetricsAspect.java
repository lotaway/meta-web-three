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
        
        try {
            metricsService.recordRequest(className, methodName);
            
            Object result = joinPoint.proceed();
            
            long executionTime = System.currentTimeMillis() - startTime;
            metricsService.recordExecutionTime(className, methodName, executionTime);
            metricsService.recordSuccess(className, methodName);
            
            if (executionTime > 3000) {
                if (alertService != null) {
                    alertService.triggerAlert(
                        "SLOW_METHOD",
                        String.format("Method %s.%s executed in %d ms", className, methodName, executionTime)
                    );
                }
            }
            
            return result;
            
        } catch (Exception ex) {
            long executionTime = System.currentTimeMillis() - startTime;
            metricsService.recordExecutionTime(className, methodName, executionTime);
            metricsService.recordError(className, methodName, ex.getClass().getSimpleName());
            
            if (alertService != null) {
                alertService.recordException(className, methodName, ex);
            }
            
            throw ex;
        }
    }
}
