package com.metawebthree.common.audit;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.reflect.MethodSignature;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.aop.support.AopUtils;
import org.springframework.core.annotation.AnnotatedElementUtils;
import org.springframework.security.core.Authentication;
import org.springframework.security.core.context.SecurityContextHolder;
import org.springframework.web.context.request.RequestContextHolder;
import org.springframework.web.context.request.ServletRequestAttributes;

import jakarta.servlet.http.HttpServletRequest;
import java.lang.reflect.Method;
import java.time.LocalDateTime;
import java.util.Map;

@Aspect
public class OperationLogAspect {

    private static final Logger log = LoggerFactory.getLogger(OperationLogAspect.class);
    private static final ObjectMapper objectMapper = new ObjectMapper();
    private static final int MAX_PARAMS_LENGTH = 2000;
    private static final String STATUS_SUCCESS = "SUCCESS";
    private static final String STATUS_FAILURE = "FAILURE";

    @Autowired
    private OperationLogService operationLogService;

    @Around("@annotation(com.metawebthree.common.annotations.LogMethod)")
    public Object logOperation(ProceedingJoinPoint joinPoint) throws Throwable {
        long startTime = System.currentTimeMillis();
        MethodSignature signature = (MethodSignature) joinPoint.getSignature();
        Method method = signature.getMethod();
        Method targetMethod = AopUtils.getMostSpecificMethod(method, joinPoint.getTarget().getClass());
        com.metawebthree.common.annotations.LogMethod logMethod = AnnotatedElementUtils.findMergedAnnotation(
                targetMethod,
                com.metawebthree.common.annotations.LogMethod.class
        );

        OperationLog operationLog = initOperationLog(logMethod, signature, method);
        setUserInfoFromAuth(operationLog);
        setRequestInfoFromContext(joinPoint, operationLog, logMethod.param());
        extractEntityInfo(joinPoint.getArgs(), operationLog);

        return executeWithLogging(joinPoint, operationLog, startTime);
    }

    private Object executeWithLogging(ProceedingJoinPoint joinPoint, OperationLog operationLog, long startTime) throws Throwable {
        try {
            Object result = joinPoint.proceed();
            operationLog.setStatus(STATUS_SUCCESS);
            return result;
        } catch (Throwable error) {
            operationLog.setStatus(STATUS_FAILURE);
            operationLog.setErrorMessage(error.getClass().getSimpleName());
            throw error;
        } finally {
            operationLog.setExecutionTime(System.currentTimeMillis() - startTime);
            saveOperationLog(operationLog);
        }
    }

    private OperationLog initOperationLog(com.metawebthree.common.annotations.LogMethod logMethod,
                                           MethodSignature signature, Method method) {
        OperationLog operationLog = new OperationLog();
        operationLog.setOperationTime(LocalDateTime.now());
        operationLog.setOperation(logMethod.value().isBlank() ? method.getName() : logMethod.value());
        operationLog.setMethod(signature.getDeclaringTypeName() + "." + method.getName());
        return operationLog;
    }

    private void setUserInfoFromAuth(OperationLog operationLog) {
        try {
            Authentication authentication = SecurityContextHolder.getContext().getAuthentication();
            if (authentication != null && authentication.isAuthenticated()) {
                String username = authentication.getName();
                operationLog.setUsername(username);
                operationLog.setUserId(tryExtractUserId(authentication));
            }
        } catch (Exception error) {
            log.warn("Failed to extract audit user metadata: {}", error.getClass().getSimpleName());
        }
    }

    private void setRequestInfoFromContext(ProceedingJoinPoint joinPoint, OperationLog operationLog, boolean includeParams) {
        try {
            ServletRequestAttributes attributes = (ServletRequestAttributes) RequestContextHolder.getRequestAttributes();
            if (attributes == null) return;
            HttpServletRequest request = attributes.getRequest();
            operationLog.setIp(getClientIp(request));
            if (!includeParams) return;
            try {
                String params = objectMapper.writeValueAsString(joinPoint.getArgs());
                operationLog.setParams(params.length() > MAX_PARAMS_LENGTH ? params.substring(0, MAX_PARAMS_LENGTH) : params);
            } catch (JsonProcessingException error) {
                log.warn("Failed to serialize operation parameters: {}", error.getClass().getSimpleName());
            }
        } catch (Exception error) {
            log.warn("Failed to extract operation request metadata: {}", error.getClass().getSimpleName());
        }
    }

    private void saveOperationLog(OperationLog operationLog) {
        try {
            operationLogService.save(operationLog);
        } catch (Exception error) {
            log.warn("Failed to save operation log: {}", error.getClass().getSimpleName());
        }
    }

    private Long tryExtractUserId(Authentication authentication) {
        Long userId = extractNumericId(authentication.getPrincipal());
        if (userId != null) return userId;
        userId = extractNumericId(authentication.getDetails());
        if (userId != null) return userId;
        return parsePositiveLong(authentication.getName());
    }

    private Long extractNumericId(Object source) {
        if (source == null) return null;
        if (source instanceof Number number) return parsePositiveLong(number);
        if (source instanceof Map<?, ?> values) {
            for (String key : new String[]{"userId", "user_id", "id", "sub"}) {
                Long userId = parsePositiveLong(values.get(key));
                if (userId != null) return userId;
            }
        }
        for (String methodName : new String[]{"getUserId", "getId"}) {
            try {
                Object value = source.getClass().getMethod(methodName).invoke(source);
                Long userId = parsePositiveLong(value);
                if (userId != null) return userId;
            } catch (ReflectiveOperationException ignored) {
            }
        }
        return null;
    }

    private Long parsePositiveLong(Object value) {
        if (value == null) return null;
        try {
            long id = Long.parseLong(value.toString());
            return id > 0 ? id : null;
        } catch (NumberFormatException ignored) {
            return null;
        }
    }

    private void extractEntityInfo(Object[] args, OperationLog operationLog) {
        if (args == null || args.length == 0) {
            return;
        }
        for (Object arg : args) {
            if (trySetEntityInfo(arg, operationLog)) {
                break;
            }
        }
    }

    private boolean trySetEntityInfo(Object arg, OperationLog operationLog) {
        if (arg == null) {
            return false;
        }
        try {
            Method getIdMethod = arg.getClass().getMethod("getId");
            Object id = getIdMethod.invoke(arg);
            if (id != null) {
                operationLog.setEntityType(arg.getClass().getSimpleName());
                operationLog.setEntityId(Long.valueOf(id.toString()));
                return true;
            }
        } catch (NoSuchMethodException e) {
            log.trace("Argument {} has no getId() method", arg.getClass().getName());
        } catch (Exception error) {
            log.warn("Error extracting entity info from {}: {}", arg.getClass().getName(), error.getClass().getSimpleName());
        }
        return false;
    }

    private String getClientIp(HttpServletRequest request) {
        String[] headerNames = {
                "X-Forwarded-For",
                "Proxy-Client-IP",
                "WL-Proxy-Client-IP",
                "HTTP_CLIENT_IP",
                "HTTP_X_FORWARDED_FOR"
        };

        for (String header : headerNames) {
            String ip = request.getHeader(header);
            if (ip != null && ip.length() > 0 && !"unknown".equalsIgnoreCase(ip)) {
                return ip.split(",")[0].trim();
            }
        }
        return request.getRemoteAddr();
    }
}
