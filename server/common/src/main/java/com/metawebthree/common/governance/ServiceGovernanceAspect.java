package com.metawebthree.common.governance;

import io.github.resilience4j.circuitbreaker.CircuitBreaker;
import io.github.resilience4j.circuitbreaker.CircuitBreakerConfig;
import io.github.resilience4j.circuitbreaker.CircuitBreakerRegistry;
import io.github.resilience4j.ratelimiter.RateLimiter;
import io.github.resilience4j.ratelimiter.RateLimiterConfig;
import io.github.resilience4j.ratelimiter.RateLimiterRegistry;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.reflect.MethodSignature;
import org.springframework.core.annotation.Order;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;

@Aspect
@ConditionalOnMissingBean(ServiceGovernanceAspect.class)
@Order(1)
@Slf4j
@RequiredArgsConstructor
public class ServiceGovernanceAspect {

    private final CircuitBreakerRegistry circuitBreakerRegistry;
    private final RateLimiterRegistry rateLimiterRegistry;
    private final ServiceGovernanceProperties properties;

    @Around("@within(org.apache.dubbo.config.annotation.DubboService) || " +
            "@annotation(org.apache.dubbo.config.annotation.DubboService)")
    public Object governDubboServiceCall(ProceedingJoinPoint joinPoint) throws Throwable {
        if (!properties.isEnabled()) return joinPoint.proceed();
        String serviceName = getServiceName(joinPoint);
        String methodName = getMethodName(joinPoint);
        log.debug("Applying governance to {}.{}", serviceName, methodName);
        try {
            return executeGovernedCall(joinPoint, serviceName, methodName);
        } catch (RuntimeException e) {
            return rethrowCause(e);
        }
    }

    private Object executeGovernedCall(
            ProceedingJoinPoint joinPoint,
            String serviceName,
            String methodName) throws Throwable {
        String circuitBreakerName = serviceName;
        if (!properties.getRateLimiter().isEnabled()) {
            return applyCircuitBreaker(joinPoint, circuitBreakerName);
        }
        return applyRateLimiter(joinPoint, serviceName + "-" + methodName, circuitBreakerName);
    }

    private Object applyRateLimiter(
            ProceedingJoinPoint joinPoint,
            String rateLimiterName,
            String circuitBreakerName) {
        RateLimiter rateLimiter = getOrCreateRateLimiter(rateLimiterName);
        return RateLimiter.decorateSupplier(rateLimiter, () -> executeCircuitBreaker(joinPoint, circuitBreakerName)).get();
    }

    private Object executeCircuitBreaker(ProceedingJoinPoint joinPoint, String circuitBreakerName) {
        try {
            return applyCircuitBreaker(joinPoint, circuitBreakerName);
        } catch (Throwable e) {
            throw new RuntimeException(e);
        }
    }

    private Object rethrowCause(RuntimeException exception) throws Throwable {
        if (exception.getCause() != null) throw exception.getCause();
        throw exception;
    }

    private Object applyCircuitBreaker(ProceedingJoinPoint joinPoint, String circuitBreakerName) throws Throwable {
        if (!properties.getCircuitBreaker().isEnabled()) {
            return joinPoint.proceed();
        }

        CircuitBreaker circuitBreaker = getOrCreateCircuitBreaker(circuitBreakerName);
        return CircuitBreaker.decorateSupplier(circuitBreaker, () -> {
            try {
                return joinPoint.proceed();
            } catch (Throwable e) {
                throw new RuntimeException(e);
            }
        }).get();
    }

    private CircuitBreaker getOrCreateCircuitBreaker(String name) {
        return circuitBreakerRegistry.getAllCircuitBreakers().stream()
                .filter(cb -> cb.getName().equals(name))
                .findFirst()
                .orElseGet(() -> {
                    CircuitBreakerConfig config = CircuitBreakerConfig.custom()
                            .slidingWindowSize(properties.getCircuitBreaker().getSlidingWindowSize())
                            .minimumNumberOfCalls(properties.getCircuitBreaker().getMinimumNumberOfCalls())
                            .failureRateThreshold(properties.getCircuitBreaker().getFailureRateThreshold())
                            .slowCallRateThreshold(properties.getCircuitBreaker().getSlowCallRateThreshold())
                            .slowCallDurationThreshold(properties.getCircuitBreaker().getSlowCallDurationThreshold())
                            .waitDurationInOpenState(properties.getCircuitBreaker().getWaitDurationInOpenState())
                            .permittedNumberOfCallsInHalfOpenState(properties.getCircuitBreaker().getPermittedNumberOfCallsInHalfOpenState())
                            .automaticTransitionFromOpenToHalfOpenEnabled(properties.getCircuitBreaker().isAutomaticTransitionFromOpenToHalfOpenEnabled())
                            .build();
                    CircuitBreaker cb = circuitBreakerRegistry.circuitBreaker(name, config);
                    log.info("Created CircuitBreaker: {}", name);
                    return cb;
                });
    }

    private RateLimiter getOrCreateRateLimiter(String name) {
        return rateLimiterRegistry.getAllRateLimiters().stream()
                .filter(rl -> rl.getName().equals(name))
                .findFirst()
                .orElseGet(() -> {
                    RateLimiterConfig config = RateLimiterConfig.custom()
                            .limitForPeriod(properties.getRateLimiter().getLimitForPeriod())
                            .limitRefreshPeriod(properties.getRateLimiter().getLimitRefreshPeriod())
                            .timeoutDuration(properties.getRateLimiter().getTimeoutDuration())
                            .build();
                    RateLimiter rl = rateLimiterRegistry.rateLimiter(name, config);
                    log.info("Created RateLimiter: {}", name);
                    return rl;
                });
    }

    private String getServiceName(ProceedingJoinPoint joinPoint) {
        Class<?> targetClass = joinPoint.getTarget().getClass();
        
        Class<?>[] interfaces = targetClass.getInterfaces();
        if (interfaces.length > 0) {
            String interfaceName = interfaces[0].getSimpleName();
            if (interfaceName.endsWith("Service")) {
                return interfaceName.substring(0, interfaceName.length() - 7);
            }
            return interfaceName;
        }
        
        return targetClass.getSimpleName();
    }

    private String getMethodName(ProceedingJoinPoint joinPoint) {
        MethodSignature signature = (MethodSignature) joinPoint.getSignature();
        return signature.getMethod().getName();
    }

    public CircuitBreaker.State getCircuitBreakerState(String serviceName) {
        return circuitBreakerRegistry.getAllCircuitBreakers().stream()
                .filter(cb -> cb.getName().equals(serviceName))
                .map(CircuitBreaker::getState)
                .findFirst()
                .orElse(null);
    }

    public void forceOpenCircuitBreaker(String serviceName) {
        circuitBreakerRegistry.getAllCircuitBreakers().stream()
                .filter(cb -> cb.getName().equals(serviceName))
                .findFirst()
                .ifPresent(cb -> {
                    cb.transitionToOpenState();
                    log.warn("CircuitBreaker {} forced to OPEN state", serviceName);
                });
    }

    public void closeCircuitBreaker(String serviceName) {
        circuitBreakerRegistry.getAllCircuitBreakers().stream()
                .filter(cb -> cb.getName().equals(serviceName))
                .findFirst()
                .ifPresent(cb -> {
                    cb.transitionToClosedState();
                    log.info("CircuitBreaker {} forced to CLOSED state", serviceName);
                });
    }
}
