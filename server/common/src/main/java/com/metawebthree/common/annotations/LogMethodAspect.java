package com.metawebthree.common.annotations;

import java.lang.reflect.Method;

import org.aspectj.lang.JoinPoint;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.*;
import org.aspectj.lang.reflect.MethodSignature;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.aop.support.AopUtils;
import org.springframework.core.annotation.AnnotatedElementUtils;

@Aspect
public class LogMethodAspect {

    private final Logger log = LoggerFactory.getLogger(this.getClass());

    @Pointcut("@annotation(com.metawebthree.common.annotations.LogMethod)")
    public void logMethodPointcut() {
    }

    @Before("logMethodPointcut()")
    public void logBefore(JoinPoint joinPoint) {
        LogMethod logMethod = getLogMethod(joinPoint);
        String operation = getOperationName(joinPoint, logMethod);
        if (logMethod.param()) {
            log.info("Starting operation: {} with parameters: {}", operation, joinPoint.getArgs());
            return;
        }
        log.info("Starting operation: {}", operation);
    }

    @AfterReturning(pointcut = "logMethodPointcut()", returning = "result")
    public void logAfterReturning(JoinPoint joinPoint, Object result) {
        LogMethod logMethod = getLogMethod(joinPoint);
        String operation = getOperationName(joinPoint, logMethod);
        if (logMethod.result()) {
            log.info("Completed operation: {} with result: {}", operation, result);
            return;
        }
        log.info("Completed operation: {}", operation);
    }

    @AfterThrowing(pointcut = "logMethodPointcut()", throwing = "error")
    public void logAfterThrowing(JoinPoint joinPoint, Throwable error) {
        LogMethod logMethod = getLogMethod(joinPoint);
        log.warn("Operation {} failed with {}", getOperationName(joinPoint, logMethod), error.getClass().getSimpleName());
    }

    @Around("logMethodPointcut()")
    public Object logAround(ProceedingJoinPoint joinPoint) throws Throwable {
        LogMethod logMethod = getLogMethod(joinPoint);
        if (!logMethod.timeCost()) {
            return joinPoint.proceed();
        }
        long startTime = System.nanoTime();
        Object result = joinPoint.proceed();
        long executionTime = (System.nanoTime() - startTime) / 1_000_000;
        log.info("Operation {} completed in {} ms", getOperationName(joinPoint, logMethod), executionTime);
        return result;
    }

    private LogMethod getLogMethod(JoinPoint joinPoint) {
        Method method = ((MethodSignature) joinPoint.getSignature()).getMethod();
        Method specificMethod = AopUtils.getMostSpecificMethod(method, joinPoint.getTarget().getClass());
        return AnnotatedElementUtils.findMergedAnnotation(specificMethod, LogMethod.class);
    }

    private String getOperationName(JoinPoint joinPoint, LogMethod logMethod) {
        if (!logMethod.value().isBlank()) {
            return logMethod.value();
        }
        return joinPoint.getSignature().getDeclaringTypeName() + "." + joinPoint.getSignature().getName();
    }
}
