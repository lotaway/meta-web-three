package com.metawebthree.inventory.application;

import com.metawebthree.common.generated.rpc.GetUserPhoneRequest;
import com.metawebthree.common.generated.rpc.GetUserPhoneResponse;
import com.metawebthree.common.generated.rpc.GetUserProfileRequest;
import com.metawebthree.common.generated.rpc.GetUserProfileResponse;
import com.metawebthree.common.generated.rpc.UserService;
import com.metawebthree.common.generated.rpc.platform.MessageService;
import com.metawebthree.common.generated.rpc.platform.SendEmailRequest;
import com.metawebthree.common.generated.rpc.platform.SendEmailResponse;
import com.metawebthree.inventory.application.dto.AlertNotificationDTO;
import lombok.extern.slf4j.Slf4j;
import org.apache.dubbo.config.annotation.DubboReference;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestTemplate;

import java.util.List;
import java.util.Map;

@Slf4j
@Service
public class StandardNotificationSender implements NotificationSender {

    private final RestTemplate restTemplate;

    @DubboReference(check = false, lazy = true)
    private UserService userService;

    @DubboReference(check = false, lazy = true)
    private MessageService messageService;

    @Value("${notification.sms.endpoint:}")
    private String smsEndpoint;

    @Value("${notification.sms.authorization-header:Authorization}")
    private String authorizationHeader;

    @Value("${notification.sms.authorization-scheme:Bearer}")
    private String authorizationScheme;

    @Value("${notification.sms.api-token:}")
    private String apiToken;

    public StandardNotificationSender(RestTemplate restTemplate) {
        this.restTemplate = restTemplate;
    }

    @Override
    public void sendEmail(AlertNotificationDTO notification) {
        List<Long> recipients = recipientIds(notification.getNotifyUsers());
        if (recipients.isEmpty()) return;
        for (Long userId : recipients) {
            try {
                GetUserProfileResponse profile = userService.getUserProfile(
                        GetUserProfileRequest.newBuilder().setUserId(userId).build());
                if (profile == null || !profile.getSuccess() || !profile.hasUser()
                        || profile.getUser().getEmail().isBlank()) {
                    log.warn("Skipping inventory email because recipient profile has no email: userId={}", userId);
                    continue;
                }
                SendEmailResponse response = messageService.sendEmail(SendEmailRequest.newBuilder()
                        .setTo(profile.getUser().getEmail())
                        .setTitle(notification.getTitle() == null ? "" : notification.getTitle())
                        .setContent(notification.getDescription() == null ? "" : notification.getDescription())
                        .build());
                if (response == null || !response.getSuccess()) {
                    throw new IllegalStateException("SMTP notification delivery failed");
                }
            } catch (Exception exception) {
                log.error("Inventory email delivery failed for userId={}", userId, exception);
            }
        }
    }

    @Override
    public void sendSms(AlertNotificationDTO notification) {
        List<Long> recipients = recipientIds(notification.getNotifyUsers());
        if (recipients.isEmpty()) return;
        if (smsEndpoint == null || smsEndpoint.isBlank()) {
            throw new IllegalStateException("notification.sms.endpoint is not configured");
        }
        for (Long userId : recipients) {
            try {
                GetUserPhoneResponse profile = userService.getUserPhone(
                        GetUserPhoneRequest.newBuilder().setUserId(userId).build());
                if (profile == null || !profile.getSuccess() || profile.getPhone().isBlank()) {
                    log.warn("Skipping inventory SMS because recipient profile has no phone: userId={}", userId);
                    continue;
                }
                sendSmsRequest(profile.getPhone(), notification.getDescription() == null ? "" : notification.getDescription());
            } catch (Exception exception) {
                log.error("Inventory SMS delivery failed for userId={}", userId, exception);
            }
        }
    }

    private void sendSmsRequest(String phone, String message) {
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        if (apiToken != null && !apiToken.isBlank()) {
            String authorization = authorizationScheme == null || authorizationScheme.isBlank()
                    ? apiToken
                    : authorizationScheme + " " + apiToken;
            headers.set(authorizationHeader, authorization);
        }
        Map<?, ?> response = restTemplate.postForObject(
                smsEndpoint,
                new HttpEntity<>(Map.of("to", phone, "message", message), headers),
                Map.class);
        if (response != null && Boolean.FALSE.equals(response.get("success"))) {
            throw new IllegalStateException("SMS provider rejected the notification");
        }
    }

    private List<Long> recipientIds(String recipients) {
        if (recipients == null || recipients.isBlank()) return List.of();
        return java.util.Arrays.stream(recipients.split(","))
                .map(String::trim)
                .filter(value -> !value.isEmpty())
                .map(this::parseRecipientId)
                .filter(java.util.Objects::nonNull)
                .distinct()
                .toList();
    }

    private Long parseRecipientId(String value) {
        try {
            Long userId = Long.valueOf(value);
            return userId > 0 ? userId : null;
        } catch (NumberFormatException exception) {
            log.warn("Ignoring invalid notification recipient ID");
            return null;
        }
    }
}
