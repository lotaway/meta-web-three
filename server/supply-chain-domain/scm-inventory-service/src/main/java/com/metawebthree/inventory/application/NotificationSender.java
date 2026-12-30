package com.metawebthree.inventory.application;

import com.metawebthree.inventory.application.dto.AlertNotificationDTO;

public interface NotificationSender {
    void sendEmail(AlertNotificationDTO notification);
    void sendSms(AlertNotificationDTO notification);
}
