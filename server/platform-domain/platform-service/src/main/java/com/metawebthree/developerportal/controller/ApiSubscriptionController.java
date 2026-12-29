package com.metawebthree.developerportal.controller;

import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.common.enums.ResponseStatus;
import com.metawebthree.common.exception.BusinessException;
import com.metawebthree.developerportal.dto.*;
import com.metawebthree.developerportal.service.ApiSubscriptionService;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import jakarta.validation.Valid;
import lombok.RequiredArgsConstructor;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.Map;

@Tag(name = "API Subscriptions", description = "API subscription management")
@RestController
@RequestMapping("/developer/subscriptions")
@RequiredArgsConstructor
public class ApiSubscriptionController {

    private final ApiSubscriptionService subscriptionService;

    @Operation(summary = "Request API subscription", description = "Submit a request to subscribe to specific API endpoints")
    @PostMapping("/{developerId}")
    public ResponseEntity<ApiSubscriptionResponse> requestSubscription(
        @RequestHeader(value = HeaderConstants.USER_ROLE, required = false) String userRole,
        @PathVariable String developerId,
        @Valid @RequestBody ApiSubscriptionRequest request
    ) {
        ensureAdmin(userRole);
        ApiSubscriptionResponse response = subscriptionService.requestSubscription(developerId, request);
        return ResponseEntity.status(HttpStatus.CREATED).body(response);
    }

    @Operation(summary = "Get subscription", description = "Get subscription details by ID")
    @GetMapping("/{subscriptionId}")
    public ResponseEntity<ApiSubscriptionResponse> getSubscription(
        @RequestHeader(value = HeaderConstants.USER_ROLE, required = false) String userRole,
        @PathVariable String subscriptionId
    ) {
        ensureAdmin(userRole);
        ApiSubscriptionResponse response = subscriptionService.getSubscription(subscriptionId);
        return ResponseEntity.ok(response);
    }

    @Operation(summary = "List developer subscriptions", description = "Get all subscriptions for a developer")
    @GetMapping("/developer/{developerId}")
    public ResponseEntity<List<ApiSubscriptionResponse>> getDeveloperSubscriptions(
        @RequestHeader(value = HeaderConstants.USER_ROLE, required = false) String userRole,
        @PathVariable String developerId
    ) {
        ensureAdmin(userRole);
        List<ApiSubscriptionResponse> response = subscriptionService.getDeveloperSubscriptions(developerId);
        return ResponseEntity.ok(response);
    }

    @Operation(summary = "Cancel subscription", description = "Cancel an active subscription")
    @PostMapping("/{subscriptionId}/cancel")
    public ResponseEntity<ApiSubscriptionResponse> cancelSubscription(
        @RequestHeader(value = HeaderConstants.USER_ROLE, required = false) String userRole,
        @PathVariable String subscriptionId
    ) {
        ensureAdmin(userRole);
        ApiSubscriptionResponse response = subscriptionService.cancelSubscription(subscriptionId);
        return ResponseEntity.ok(response);
    }

    @Operation(summary = "Get pending subscriptions", description = "List all subscriptions awaiting approval (Admin only)")
    @GetMapping("/admin/pending")
    public ResponseEntity<List<ApiSubscriptionResponse>> getPendingSubscriptions(
        @RequestHeader(value = HeaderConstants.USER_ROLE, required = false) String userRole
    ) {
        ensureAdmin(userRole);
        List<ApiSubscriptionResponse> response = subscriptionService.getPendingSubscriptions();
        return ResponseEntity.ok(response);
    }

    @Operation(summary = "Get active subscriptions", description = "List all active subscriptions (Admin only)")
    @GetMapping("/admin/active")
    public ResponseEntity<List<ApiSubscriptionResponse>> getActiveSubscriptions(
        @RequestHeader(value = HeaderConstants.USER_ROLE, required = false) String userRole
    ) {
        ensureAdmin(userRole);
        List<ApiSubscriptionResponse> response = subscriptionService.getActiveSubscriptions();
        return ResponseEntity.ok(response);
    }

    @Operation(summary = "Approve subscription", description = "Approve a pending subscription request (Admin only)")
    @PostMapping("/admin/{subscriptionId}/approve")
    public ResponseEntity<ApiSubscriptionResponse> approveSubscription(
        @RequestHeader(value = HeaderConstants.USER_ROLE, required = false) String userRole,
        @RequestHeader(value = HeaderConstants.USER_ID, required = false) String reviewerId,
        @RequestHeader(value = HeaderConstants.USER_NAME, required = false) String reviewerName,
        @PathVariable String subscriptionId,
        @RequestBody(required = false) Map<String, String> body
    ) {
        ensureAdmin(userRole);
        String reviewedBy = resolveReviewer(reviewerId, reviewerName);
        String note = body == null ? null : body.get("note");
        ApiSubscriptionResponse response = subscriptionService.approveSubscription(subscriptionId, reviewedBy, note);
        return ResponseEntity.ok(response);
    }

    @Operation(summary = "Activate subscription", description = "Activate an approved subscription (Admin only)")
    @PostMapping("/admin/{subscriptionId}/activate")
    public ResponseEntity<ApiSubscriptionResponse> activateSubscription(
        @RequestHeader(value = HeaderConstants.USER_ROLE, required = false) String userRole,
        @PathVariable String subscriptionId
    ) {
        ensureAdmin(userRole);
        ApiSubscriptionResponse response = subscriptionService.activateSubscription(subscriptionId);
        return ResponseEntity.ok(response);
    }

    @Operation(summary = "Reject subscription", description = "Reject a pending subscription request (Admin only)")
    @PostMapping("/admin/{subscriptionId}/reject")
    public ResponseEntity<ApiSubscriptionResponse> rejectSubscription(
        @RequestHeader(value = HeaderConstants.USER_ROLE, required = false) String userRole,
        @RequestHeader(value = HeaderConstants.USER_ID, required = false) String reviewerId,
        @RequestHeader(value = HeaderConstants.USER_NAME, required = false) String reviewerName,
        @PathVariable String subscriptionId,
        @RequestBody(required = false) Map<String, String> body
    ) {
        ensureAdmin(userRole);
        String reviewedBy = resolveReviewer(reviewerId, reviewerName);
        String reason = body == null ? "Subscription rejected" : body.getOrDefault("reason", "Subscription rejected");
        ApiSubscriptionResponse response = subscriptionService.rejectSubscription(subscriptionId, reviewedBy, reason);
        return ResponseEntity.ok(response);
    }

    @Operation(summary = "Suspend subscription", description = "Suspend an active subscription (Admin only)")
    @PostMapping("/admin/{subscriptionId}/suspend")
    public ResponseEntity<ApiSubscriptionResponse> suspendSubscription(
        @RequestHeader(value = HeaderConstants.USER_ROLE, required = false) String userRole,
        @PathVariable String subscriptionId,
        @RequestBody(required = false) Map<String, String> body
    ) {
        ensureAdmin(userRole);
        String reason = body == null ? "Subscription suspended" : body.getOrDefault("reason", "Subscription suspended");
        ApiSubscriptionResponse response = subscriptionService.suspendSubscription(subscriptionId, reason);
        return ResponseEntity.ok(response);
    }
    private String resolveReviewer(String reviewerId, String reviewerName) {
        if (reviewerId == null || reviewerId.isBlank()) {
            throw new BusinessException(ResponseStatus.FORBIDDEN);
        }
        return reviewerName == null || reviewerName.isBlank() ? reviewerId : reviewerName;
    }

    private void ensureAdmin(String userRole) {
        if (!"ADMIN".equals(userRole)) {
            throw new BusinessException(ResponseStatus.FORBIDDEN);
        }
    }
}
