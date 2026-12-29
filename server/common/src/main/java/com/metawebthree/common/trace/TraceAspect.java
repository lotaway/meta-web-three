package com.metawebthree.common.trace;

import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;

@Aspect
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
public class TraceAspect {
    
    @Autowired
    private DistributedTraceService traceService;

    @Around("(@within(org.springframework.stereotype.Service) || @within(org.apache.dubbo.config.annotation.DubboService)) && !within(com.metawebthree.common..*)")
    public Object traceMethod(ProceedingJoinPoint joinPoint) throws Throwable {
        String className = joinPoint.getTarget().getClass().getSimpleName();
        String methodName = joinPoint.getSignature().getName();
        
        TraceSpan span = traceService.startSpan(className, methodName);
        
        try {
            Object result = joinPoint.proceed();
            
            traceService.endSpan(span, "SUCCESS", null);
            
            return result;
            
        } catch (Exception ex) {
            traceService.endSpan(span, "ERROR", ex.getMessage());
            
            throw ex;
        }
    }

    @Around("@within(org.springframework.web.bind.annotation.RestController) && !within(com.metawebthree.common..*)")
    public Object traceController(ProceedingJoinPoint joinPoint) throws Throwable {
        String className = joinPoint.getTarget().getClass().getSimpleName();
        String methodName = joinPoint.getSignature().getName();
        
        TraceSpan span = traceService.startSpan(className, methodName);
        
        try {
            Object result = joinPoint.proceed();
            traceService.endSpan(span, "SUCCESS", null);
            return result;
            
        } catch (Exception ex) {
            traceService.endSpan(span, "ERROR", ex.getMessage());
            throw ex;
        }
    }
}
