package com.metawebthree.cs.interfaces.web;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.common.dto.ApiResponse;
import com.metawebthree.cs.application.AiRoutingService;
import com.metawebthree.cs.application.MessageService;
import com.metawebthree.cs.domain.model.Agent;
import com.metawebthree.cs.domain.model.Conversation;
import com.metawebthree.cs.domain.model.Message;
import com.metawebthree.cs.domain.model.enums.MessageType;
import com.metawebthree.cs.domain.model.enums.SenderType;
import com.metawebthree.cs.domain.repository.AgentRepository;
import com.metawebthree.cs.domain.repository.ConversationRepository;
import com.metawebthree.cs.infrastructure.websocket.SessionManager;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.util.List;
import java.util.Map;
import java.util.Set;

@RestController
@RequestMapping("/cs/message")
@Tag(name = "Message Controller", description = "消息接口")
public class MessageController {

    private static final Set<String> STAFF_ROLES = Set.of("ADMIN", "MANAGER");

    private final MessageService messageService;
    private final AiRoutingService aiRoutingService;
    private final AgentRepository agentRepository;
    private final ConversationRepository conversationRepository;
    private final SessionManager sessionManager;
    private final ObjectMapper objectMapper;

    public MessageController(
            MessageService messageService,
            AiRoutingService aiRoutingService,
            AgentRepository agentRepository,
            ConversationRepository conversationRepository,
            SessionManager sessionManager,
            ObjectMapper objectMapper) {
        this.messageService = messageService;
        this.aiRoutingService = aiRoutingService;
        this.agentRepository = agentRepository;
        this.conversationRepository = conversationRepository;
        this.sessionManager = sessionManager;
        this.objectMapper = objectMapper;
    }

    @Operation(summary = "发送消息")
    @PostMapping("/send")
    public ApiResponse<Message> send(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @Valid @RequestBody SendRequest request) {
        Conversation conversation = requireConversationAccess(userId, userRole, request.sessionId);
        SenderType senderType = parseSenderType(request.senderType);
        MessageType messageType = parseMessageType(request.msgType);
        if (messageType == MessageType.SYSTEM) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "SYSTEM messages cannot be sent by clients");
        }
        validateSender(userId, userRole, request.senderId, senderType, conversation);
        Message message = messageService.send(
                request.sessionId, senderType, request.senderId, messageType, request.content.trim());
        publishMessage(message, conversation);
        return ApiResponse.success(message);
    }

    @Operation(summary = "AI 聊天")
    @PostMapping("/ai-chat")
    public ApiResponse<AiChatResponse> aiChat(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @Valid @RequestBody AiChatRequest request) {
        if (!userId.equals(request.customerId)) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Customer identity mismatch");
        }
        requireConversationAccess(userId, userRole, request.sessionId);
        String reply = aiRoutingService.processWithAi(request.sessionId, userId, request.message);
        return ApiResponse.success(new AiChatResponse(reply));
    }

    @Operation(summary = "会话历史消息")
    @GetMapping("/list")
    public ApiResponse<List<Message>> list(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @RequestParam String sessionId) {
        requireConversationAccess(userId, userRole, sessionId);
        return ApiResponse.success(messageService.listBySession(sessionId));
    }

    @Operation(summary = "分页查询会话历史消息")
    @GetMapping("/listPaged")
    public ApiResponse<Map<String, Object>> listPaged(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @RequestParam String sessionId,
            @RequestParam(defaultValue = "0") int offset,
            @RequestParam(defaultValue = "20") int limit) {
        requireConversationAccess(userId, userRole, sessionId);
        if (offset < 0 || limit < 1 || limit > 200) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Invalid pagination range");
        }
        return ApiResponse.success(Map.of(
                "records", messageService.listBySessionPaged(sessionId, offset, limit),
                "total", messageService.countBySession(sessionId),
                "offset", offset,
                "limit", limit));
    }

    private Conversation requireConversationAccess(Long userId, String userRole, String sessionId) {
        if (sessionId == null || sessionId.isBlank()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "sessionId is required");
        }
        Conversation conversation = conversationRepository.findBySessionId(sessionId)
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Conversation not found"));
        if (userId.equals(conversation.getCustomerId())) return conversation;
        if (!STAFF_ROLES.contains(userRole)) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Conversation access denied");
        }
        Agent agent = agentRepository.findByAdminId(userId)
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.FORBIDDEN, "Agent access denied"));
        if (!agent.getId().equals(conversation.getAgentId())) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Conversation access denied");
        }
        return conversation;
    }

    private void validateSender(
            Long userId,
            String userRole,
            Long senderId,
            SenderType senderType,
            Conversation conversation) {
        if (senderType == SenderType.CUSTOMER) {
            validateCustomerSender(userId, senderId, conversation);
            return;
        }
        if (senderType != SenderType.AGENT) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Sender type is not allowed");
        }
        validateAgentSender(userId, userRole, senderId, conversation);
    }

    private void validateCustomerSender(Long userId, Long senderId, Conversation conversation) {
        if (!userId.equals(senderId) || !userId.equals(conversation.getCustomerId())) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Customer identity mismatch");
        }
    }

    private void validateAgentSender(
            Long userId,
            String userRole,
            Long senderId,
            Conversation conversation) {
        if (!STAFF_ROLES.contains(userRole)) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Sender type is not allowed");
        }
        Agent agent = agentRepository.findByAdminId(userId)
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.FORBIDDEN, "Agent access denied"));
        if (!agent.getId().equals(senderId) || !agent.getId().equals(conversation.getAgentId())) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Agent identity mismatch");
        }
    }

    private SenderType parseSenderType(String value) {
        try {
            return SenderType.valueOf(value);
        } catch (IllegalArgumentException e) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Invalid senderType");
        }
    }

    private MessageType parseMessageType(String value) {
        try {
            return MessageType.valueOf(value);
        } catch (IllegalArgumentException e) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Invalid msgType");
        }
    }

    private void publishMessage(Message message, Conversation conversation) {
        String payload = serializeMessage(message);
        if (message.getSenderType() == SenderType.CUSTOMER) {
            if (conversation.getAgentId() != null) sessionManager.sendToAgent(conversation.getAgentId(), payload);
            return;
        }
        sessionManager.sendToCustomer(message.getSessionId(), payload);
    }

    private String serializeMessage(Message message) {
        try {
            return objectMapper.writeValueAsString(Map.of(
                    "type", "NEW_MESSAGE",
                    "sessionId", message.getSessionId(),
                    "messageId", message.getMessageId(),
                    "senderType", message.getSenderType().name(),
                    "senderId", message.getSenderId(),
                    "msgType", message.getMsgType().name(),
                    "content", message.getContent(),
                    "timestamp", message.getTimestamp().toString()));
        } catch (JsonProcessingException e) {
            throw new IllegalStateException("Failed to serialize customer service message", e);
        }
    }

    public static class SendRequest {
        @NotBlank
        public String sessionId;

        @NotBlank
        public String senderType;

        @NotNull
        public Long senderId;

        @NotBlank
        public String msgType;

        @NotBlank
        public String content;
    }

    public static class AiChatRequest {
        @NotBlank(message = "sessionId cannot be blank")
        public String sessionId;

        @NotNull(message = "customerId cannot be null")
        public Long customerId;

        @NotBlank(message = "message cannot be blank")
        public String message;
    }

    public static class AiChatResponse {
        public String reply;

        public AiChatResponse() {}

        public AiChatResponse(String reply) {
            this.reply = reply;
        }
    }
}
