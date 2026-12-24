package com.metawebthree.message.infrastructure.rpc;

import java.util.concurrent.CompletableFuture;

import org.apache.dubbo.config.annotation.DubboService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.metawebthree.common.generated.rpc.platform.MessageService;
import com.metawebthree.common.generated.rpc.platform.SendEmailRequest;
import com.metawebthree.common.generated.rpc.platform.SendEmailResponse;
import com.metawebthree.email.EmailSendService;
import com.metawebthree.message.application.NotificationService;
import com.metawebthree.common.generated.rpc.platform.SendInAppNotificationRequest;
import com.metawebthree.common.generated.rpc.platform.SendInAppNotificationResponse;

@DubboService
public class MessageRPCServiceImpl implements MessageService {

    private static final Logger logger = LoggerFactory.getLogger(MessageRPCServiceImpl.class);

    private final EmailSendService emailSendService;
    private final NotificationService notificationService;

    public MessageRPCServiceImpl(EmailSendService emailSendService, NotificationService notificationService) {
        this.emailSendService = emailSendService;
        this.notificationService = notificationService;
    }

    @Override
    public SendEmailResponse sendEmail(SendEmailRequest request) {
        boolean success = emailSendService.send(request.getTo(), request.getTitle(), request.getContent());
        if (!success) {
            logger.warn("Email delivery failed via Dubbo: to={}", request.getTo());
        }
        return SendEmailResponse.newBuilder().setSuccess(success).build();
    }

    @Override
    public SendInAppNotificationResponse sendInAppNotification(SendInAppNotificationRequest request) {
        notificationService.createNotification(
                request.getUserId(),
                request.getTitle(),
                request.getContent(),
                request.getType(),
                request.getRelatedId(),
                request.getIcon(),
                request.getImageUrl());
        return SendInAppNotificationResponse.newBuilder().setSuccess(true).build();
    }

    @Override
    public CompletableFuture<SendInAppNotificationResponse> sendInAppNotificationAsync(SendInAppNotificationRequest request) {
        return CompletableFuture.completedFuture(sendInAppNotification(request));
    }

    @Override
    public CompletableFuture<SendEmailResponse> sendEmailAsync(SendEmailRequest request) {
        return CompletableFuture.completedFuture(sendEmail(request));
    }
}