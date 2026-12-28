package com.metawebthree.common.aop;

import lombok.extern.slf4j.Slf4j;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.Pointcut;
import org.aspectj.lang.reflect.MethodSignature;

@Slf4j
@Aspect
public class LoggerAop {

    @Pointcut("execution(* com.metawebthree.*.*Controller.*(..))")
    private void pt() {}

    @Around("pt()")
    public Object recordControllerInvoke(ProceedingJoinPoint proceedingJoinPoint) throws Throwable {
        long startTime = System.nanoTime();
        MethodSignature signature = (MethodSignature) proceedingJoinPoint.getSignature();
        String methodName = signature.getName();
        String className = signature.getDeclaringTypeName();
        try {
            Object result = proceedingJoinPoint.proceed();
            log.info("Controller invoke: {}.{}, time cost: {} ms", className, methodName, (System.nanoTime() - startTime) / 1_000_000);
            return result;
        } catch (Throwable error) {
            log.warn("Controller invoke failed: {}.{}, error: {}, time cost: {} ms", className, methodName, error.getClass().getSimpleName(), (System.nanoTime() - startTime) / 1_000_000);
            throw error;
        }
    }
}
