package com.meta.common.audit;

import com.baomidou.mybatisplus.core.conditions.query.QueryWrapper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;

import jakarta.servlet.http.HttpServletRequest;
import java.time.LocalDateTime;
import java.util.List;

@ConditionalOnClass(name = "com.baomidou.mybatisplus.core.mapper.BaseMapper")
@ConditionalOnMissingBean(AuditLogService.class)
@ConditionalOnProperty(prefix = "meta.common.features.legacy-audit", name = "enabled", havingValue = "true")
public class AuditLogService {

    private static final Logger logger = LoggerFactory.getLogger(AuditLogService.class);

    @Autowired
    private AuditLogRepository auditLogRepository;

    @Autowired(required = false)
    private HttpServletRequest httpServletRequest;

    public AuditLog log(AuditLog auditLog) {
        populateRequestContext(auditLog);
        if (auditLog.getOperationTime() == null) auditLog.setOperationTime(LocalDateTime.now());
        try {
            auditLogRepository.insert(auditLog);
            return auditLog;
        } catch (Exception exception) {
            logger.error("Failed to save audit log", exception);
            throw new IllegalStateException("Failed to save audit log", exception);
        }
    }

    private void populateRequestContext(AuditLog auditLog) {
        if (httpServletRequest == null) return;
        if (auditLog.getIpAddress() == null) auditLog.setIpAddress(getClientIpAddress(httpServletRequest));
        if (auditLog.getRequestUrl() == null) auditLog.setRequestUrl(httpServletRequest.getRequestURI());
        if (auditLog.getRequestMethod() == null) auditLog.setRequestMethod(httpServletRequest.getMethod());
    }

    public AuditLog log(String operationType, String resourceType, String resourceId,
                       String description, String username, Long userId) {
        AuditLog auditLog = new AuditLog();
        auditLog.setOperationType(operationType);
        auditLog.setResourceType(resourceType);
        auditLog.setResourceId(resourceId);
        auditLog.setDescription(description);
        auditLog.setUsername(username);
        auditLog.setUserId(userId);
        auditLog.setResult("SUCCESS");

        return log(auditLog);
    }

    public AuditLog logFailure(String operationType, String resourceType, String resourceId,
                              String description, String errorMessage, String username, Long userId) {
        AuditLog auditLog = new AuditLog();
        auditLog.setOperationType(operationType);
        auditLog.setResourceType(resourceType);
        auditLog.setResourceId(resourceId);
        auditLog.setDescription(description);
        auditLog.setResult("FAILURE");
        auditLog.setErrorMessage(errorMessage);
        auditLog.setUsername(username);
        auditLog.setUserId(userId);

        return log(auditLog);
    }

    public AuditLog findById(Long id) {
        return auditLogRepository.selectById(id);
    }

    public List<AuditLog> findAll() {
        return auditLogRepository.selectList(null);
    }

    public List<AuditLog> findByCondition(AuditLogQueryCondition condition) {
        QueryWrapper<AuditLog> wrapper = new QueryWrapper<>();
        applyConditionFilters(wrapper, condition);
        wrapper.orderByDesc("operation_time");
        return auditLogRepository.selectList(wrapper);
    }

    private void applyConditionFilters(QueryWrapper<AuditLog> wrapper, AuditLogQueryCondition condition) {
        wrapper.eq(condition.getUserId() != null, "user_id", condition.getUserId());
        wrapper.eq(condition.getUsername() != null, "username", condition.getUsername());
        wrapper.eq(condition.getOperationType() != null, "operation_type", condition.getOperationType());
        wrapper.eq(condition.getResourceType() != null, "resource_type", condition.getResourceType());
        wrapper.eq(condition.getResourceId() != null, "resource_id", condition.getResourceId());
        wrapper.eq(condition.getResult() != null, "result", condition.getResult());
        wrapper.ge(condition.getStartTime() != null, "operation_time", condition.getStartTime());
        wrapper.le(condition.getEndTime() != null, "operation_time", condition.getEndTime());
        wrapper.eq(condition.getIpAddress() != null, "ip_address", condition.getIpAddress());
        wrapper.eq(condition.getRequestUrl() != null, "request_url", condition.getRequestUrl());
    }

    public List<AuditLog> findByTimeRange(LocalDateTime startTime, LocalDateTime endTime) {
        return auditLogRepository.findByOperationTimeBetweenOrderByOperationTimeDesc(startTime, endTime);
    }

    public List<AuditLog> findByUsername(String username) {
        return auditLogRepository.findByUsernameOrderByOperationTimeDesc(username);
    }

    public List<AuditLog> findByOperationType(String operationType) {
        return auditLogRepository.findByOperationTypeOrderByOperationTimeDesc(operationType);
    }

    public List<AuditLog> findByResourceType(String resourceType) {
        return auditLogRepository.findByResourceTypeOrderByOperationTimeDesc(resourceType);
    }

    public int cleanupBefore(LocalDateTime time) {
        return auditLogRepository.deleteBefore(time);
    }

    public long count() {
        return auditLogRepository.selectCount(null);
    }

    public void clearAll() {
        auditLogRepository.delete(null);
    }

    private String getClientIpAddress(HttpServletRequest request) {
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
