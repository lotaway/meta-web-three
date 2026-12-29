package com.metawebthree.common.alert;

import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;

@Aspect
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
public class AlertAspect {
    
    @Autowired
    private AlertService alertService;

    @Around("(@within(org.springframework.stereotype.Service) || @within(org.apache.dubbo.config.annotation.DubboService)) && !within(com.metawebthree.common..*)")
    public Object monitorServiceMethod(ProceedingJoinPoint joinPoint) throws Throwable {
        String className = joinPoint.getTarget().getClass().getSimpleName();
        String methodName = joinPoint.getSignature().getName();
        long startTime = System.currentTimeMillis();
        try {
            Object result = joinPoint.proceed();
            alertSlowMethod(className, methodName, System.currentTimeMillis() - startTime);
            return result;
        } catch (Exception e) {
            alertService.recordException(className, methodName, e);
            throw e;
        }
    }

    private void alertSlowMethod(String className, String methodName, long executionTime) {
        if (executionTime <= 5000) return;
        alertService.triggerAlert("SLOW_METHOD",
                String.format("Method %s.%s executed in %d ms", className, methodName, executionTime));
    }

    @Around("@within(org.springframework.web.bind.annotation.RestController)")
    public Object monitorControllerMethod(ProceedingJoinPoint joinPoint) throws Throwable {
        String className = joinPoint.getTarget().getClass().getSimpleName();
        String methodName = joinPoint.getSignature().getName();
        
        try {
            return joinPoint.proceed();
        } catch (Exception ex) {
            alertService.recordException(className, methodName, ex);
            throw ex;
        }
    }
}
