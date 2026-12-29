package com.meta.common.audit;

import java.time.LocalDateTime;

public class AuditLogQueryCondition {

    private Long userId;
    private String username;
    private String operationType;
    private String resourceType;
    private String resourceId;
    private String result;
    private LocalDateTime startTime;
    private LocalDateTime endTime;
    private String ipAddress;
    private String requestUrl;

    public AuditLogQueryCondition() {
    }

    public boolean matches(AuditLog log) {
        return matchesIdentity(log)
                && matchesOperation(log)
                && matchesTimeRange(log)
                && matchesRequest(log);
    }

    private boolean matchesIdentity(AuditLog log) {
        return matches(userId, log.getUserId())
                && matches(username, log.getUsername());
    }

    private boolean matchesOperation(AuditLog log) {
        return matches(operationType, log.getOperationType())
                && matches(resourceType, log.getResourceType())
                && matches(resourceId, log.getResourceId())
                && matches(result, log.getResult());
    }

    private boolean matchesTimeRange(AuditLog log) {
        if (startTime == null && endTime == null) return true;
        LocalDateTime operationTime = log.getOperationTime();
        return operationTime != null
                && (startTime == null || !operationTime.isBefore(startTime))
                && (endTime == null || !operationTime.isAfter(endTime));
    }

    private boolean matchesRequest(AuditLog log) {
        return matches(ipAddress, log.getIpAddress())
                && matches(requestUrl, log.getRequestUrl());
    }

    private boolean matches(Object expected, Object actual) {
        return expected == null || expected.equals(actual);
    }

    public Long getUserId() {
        return userId;
    }

    public void setUserId(Long userId) {
        this.userId = userId;
    }

    public String getUsername() {
        return username;
    }

    public void setUsername(String username) {
        this.username = username;
    }

    public String getOperationType() {
        return operationType;
    }

    public void setOperationType(String operationType) {
        this.operationType = operationType;
    }

    public String getResourceType() {
        return resourceType;
    }

    public void setResourceType(String resourceType) {
        this.resourceType = resourceType;
    }

    public String getResourceId() {
        return resourceId;
    }

    public void setResourceId(String resourceId) {
        this.resourceId = resourceId;
    }

    public String getResult() {
        return result;
    }

    public void setResult(String result) {
        this.result = result;
    }

    public LocalDateTime getStartTime() {
        return startTime;
    }

    public void setStartTime(LocalDateTime startTime) {
        this.startTime = startTime;
    }

    public LocalDateTime getEndTime() {
        return endTime;
    }

    public void setEndTime(LocalDateTime endTime) {
        this.endTime = endTime;
    }

    public String getIpAddress() {
        return ipAddress;
    }

    public void setIpAddress(String ipAddress) {
        this.ipAddress = ipAddress;
    }

    public String getRequestUrl() {
        return requestUrl;
    }

    public void setRequestUrl(String requestUrl) {
        this.requestUrl = requestUrl;
    }
}
