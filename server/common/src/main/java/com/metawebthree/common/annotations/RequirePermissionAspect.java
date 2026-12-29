package com.metawebthree.common.annotations;

import java.lang.reflect.Method;
import java.util.List;

import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.Pointcut;
import org.aspectj.lang.reflect.MethodSignature;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.aop.support.AopUtils;
import org.springframework.core.annotation.AnnotatedElementUtils;
import org.springframework.http.HttpStatus;
import org.springframework.web.context.request.RequestContextHolder;
import org.springframework.web.context.request.ServletRequestAttributes;
import org.springframework.web.server.ResponseStatusException;

import com.metawebthree.common.auth.TokenBlacklistChecker;
import com.metawebthree.common.constants.HeaderConstants;

import jakarta.servlet.http.HttpServletRequest;


@Aspect
public class RequirePermissionAspect {

    private final ObjectProvider<PermissionChecker> permissionCheckers;
    private final ObjectProvider<TokenBlacklistChecker> tokenBlacklistService;

    public RequirePermissionAspect(ObjectProvider<PermissionChecker> permissionCheckers,
                                   ObjectProvider<TokenBlacklistChecker> tokenBlacklistService) {
        this.permissionCheckers = permissionCheckers;
        this.tokenBlacklistService = tokenBlacklistService;
    }

    @Pointcut("@annotation(com.metawebthree.common.annotations.RequirePermission)")
    public void permissionPointcut() {
    }

    @Around("permissionPointcut()")
    public Object checkPermission(ProceedingJoinPoint joinPoint) throws Throwable {
        Method targetMethod = resolveTargetMethod(joinPoint);
        RequirePermission annotation = resolvePermission(targetMethod);
        List<PermissionChecker> checkers = permissionCheckers.orderedStream().toList();
        requirePermissionCheckers(checkers);
        validateTokenBlacklist();
        requirePermission(checkers, annotation.value());
        return joinPoint.proceed();
    }

    private Method resolveTargetMethod(ProceedingJoinPoint joinPoint) {
        Method method = ((MethodSignature) joinPoint.getSignature()).getMethod();
        return AopUtils.getMostSpecificMethod(method, joinPoint.getTarget().getClass());
    }

    private RequirePermission resolvePermission(Method targetMethod) {
        RequirePermission annotation = AnnotatedElementUtils.findMergedAnnotation(targetMethod, RequirePermission.class);
        if (annotation == null) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Permission annotation could not be resolved");
        }
        return annotation;
    }

    private void requirePermissionCheckers(List<PermissionChecker> checkers) {
        if (checkers.isEmpty()) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN,
                    "No PermissionChecker is configured for this service");
        }
    }

    private void validateTokenBlacklist() {
        TokenBlacklistChecker blacklist = tokenBlacklistService.getIfAvailable();
        if (blacklist == null) return;
        String originalToken = getRequestHeader("X-Original-Token");
        if (originalToken != null && blacklist.isBlacklisted(originalToken)) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Token has been revoked");
        }
    }

    private void requirePermission(List<PermissionChecker> checkers, String permission) {
        Long userId = getUserIdFromRequest();
        if (userId == null) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Missing X-User-Id header");
        }
        boolean granted = checkers.stream().anyMatch(checker -> checker.hasPermission(userId, permission));
        if (!granted) throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Permission denied: " + permission);
    }

    private String getRequestHeader(String name) {
        ServletRequestAttributes attributes = currentRequestAttributes();
        return attributes == null ? null : attributes.getRequest().getHeader(name);
    }

    private Long getUserIdFromRequest() {
        ServletRequestAttributes attributes = currentRequestAttributes();
        if (attributes == null) {
            return null;
        }
        HttpServletRequest request = attributes.getRequest();
        String userId = request.getHeader(HeaderConstants.USER_ID);
        if (userId == null || userId.isBlank()) {
            return null;
        }
        try {
            long parsedUserId = Long.parseLong(userId);
            return parsedUserId > 0 ? parsedUserId : null;
        } catch (NumberFormatException exception) {
            return null;
        }
    }

    private ServletRequestAttributes currentRequestAttributes() {
        return RequestContextHolder.getRequestAttributes() instanceof ServletRequestAttributes attributes
                ? attributes
                : null;
    }
}
