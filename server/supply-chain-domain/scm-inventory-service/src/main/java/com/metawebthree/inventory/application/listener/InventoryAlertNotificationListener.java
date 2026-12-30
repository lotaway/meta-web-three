package com.metawebthree.inventory.application.listener;

import com.metawebthree.common.generated.rpc.platform.MessageService;
import com.metawebthree.common.generated.rpc.platform.SendInAppNotificationRequest;
import com.metawebthree.common.generated.rpc.platform.SendInAppNotificationResponse;
import com.metawebthree.inventory.application.NotificationSender;
import com.metawebthree.inventory.application.dto.AlertNotificationDTO;
import com.metawebthree.inventory.application.event.InventoryAlertCreatedEvent;
import lombok.extern.slf4j.Slf4j;
import org.apache.dubbo.config.annotation.DubboReference;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.event.EventListener;
import org.springframework.scheduling.annotation.Async;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestTemplate;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Component
@Slf4j
public class InventoryAlertNotificationListener {

    private final RestTemplate restTemplate;
    private final NotificationSender notificationSender;

    @DubboReference(check = false, lazy = true)
    private MessageService messageService;

    @Value("${notification.dingtalk-webhook-url:}")
    private String dingTalkWebhookUrl;

    public InventoryAlertNotificationListener(
            RestTemplate restTemplate,
            NotificationSender notificationSender) {
        this.restTemplate = restTemplate;
        this.notificationSender = notificationSender;
    }

    @Async
    @EventListener
    public void handleAlertCreated(InventoryAlertCreatedEvent event) {
        AlertNotificationDTO notification = event.getNotification();
        if (notification.getNotificationChannels() == null || notification.getNotificationChannels().isBlank()) return;
        for (String channel : notification.getNotificationChannels().split(",")) {
            try {
                sendNotification(channel.trim(), notification);
            } catch (Exception exception) {
                log.error("Failed to send inventory alert notification: channel={}, alertCode={}",
                        channel, notification.getAlertCode(), exception);
            }
        }
    }

    private void sendNotification(String channel, AlertNotificationDTO notification) {
        switch (channel.toUpperCase(java.util.Locale.ROOT)) {
            case "EMAIL" -> notificationSender.sendEmail(notification);
            case "SMS" -> notificationSender.sendSms(notification);
            case "IN_APP" -> sendInAppNotification(notification);
            case "DINGTALK" -> sendDingTalkNotification(notification);
            default -> log.warn("Unknown inventory notification channel: {}", channel);
        }
    }

    private void sendInAppNotification(AlertNotificationDTO notification) {
        for (Long userId : parseRecipientIds(notification.getNotifyUsers())) {
            SendInAppNotificationResponse response = messageService.sendInAppNotification(
                    SendInAppNotificationRequest.newBuilder()
                            .setUserId(userId)
                            .setTitle(notification.getTitle())
                            .setContent(notification.getDescription())
                            .setType("INVENTORY_ALERT")
                            .setRelatedId(notification.getAlertCode())
                            .setIcon("warning")
                            .build());
            if (response == null || !response.getSuccess()) {
                throw new IllegalStateException("Platform notification service rejected the request");
            }
        }
    }

    private List<Long> parseRecipientIds(String recipients) {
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
            log.warn("Ignoring invalid inventory notification recipient ID");
            return null;
        }
    }

    private void sendDingTalkNotification(AlertNotificationDTO notification) {
        if (dingTalkWebhookUrl == null || dingTalkWebhookUrl.isBlank()) return;
        Map<String, Object> text = Map.of(
                "content",
                String.format("【库存预警】%s\n%s", notification.getTitle(), notification.getDescription()));
        Map<String, Object> payload = new HashMap<>();
        payload.put("msgtype", "text");
        payload.put("text", text);
        restTemplate.postForEntity(dingTalkWebhookUrl, payload, Void.class);
    }
}
