package com.metawebthree.cs.interfaces.web;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.common.dto.ApiResponse;
import com.metawebthree.cs.application.ConversationService;
import com.metawebthree.cs.domain.model.Agent;
import com.metawebthree.cs.domain.model.Conversation;
import com.metawebthree.cs.domain.model.enums.ChannelType;
import com.metawebthree.cs.domain.repository.AgentRepository;
import com.metawebthree.cs.domain.repository.ConversationRepository;
import com.metawebthree.cs.infrastructure.websocket.SessionManager;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import jakarta.validation.Valid;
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
@RequestMapping("/cs/conversation")
@Tag(name = "Conversation Controller", description = "客服会话接口")
public class ConversationController {

    private static final Set<String> STAFF_ROLES = Set.of("ADMIN", "MANAGER");

    private final ConversationService conversationService;
    private final AgentRepository agentRepository;
    private final ConversationRepository conversationRepository;
    private final SessionManager sessionManager;
    private final ObjectMapper objectMapper;

    public ConversationController(
            ConversationService conversationService,
            AgentRepository agentRepository,
            ConversationRepository conversationRepository,
            SessionManager sessionManager,
            ObjectMapper objectMapper) {
        this.conversationService = conversationService;
        this.agentRepository = agentRepository;
        this.conversationRepository = conversationRepository;
        this.sessionManager = sessionManager;
        this.objectMapper = objectMapper;
    }

    @Operation(summary = "创建会话")
    @PostMapping("/create")
    public ApiResponse<Conversation> create(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @Valid @RequestBody CreateRequest request) {
        Conversation conversation = conversationService.create(
                userId, request.channel, request.productId, request.orderId);
        return ApiResponse.success(conversation);
    }

    @Operation(summary = "关闭会话")
    @PostMapping("/close")
    public ApiResponse<Void> close(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @RequestParam String sessionId) {
        requireConversationAccess(userId, userRole, sessionId);
        conversationService.close(sessionId);
        publishSessionClosed(sessionId, findConversation(sessionId));
        return ApiResponse.success();
    }

    @Operation(summary = "打分评价")
    @PostMapping("/rate")
    public ApiResponse<Void> rate(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestParam String sessionId,
            @RequestParam Integer score) {
        Conversation conversation = findConversation(sessionId);
        if (!userId.equals(conversation.getCustomerId())) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Conversation access denied");
        }
        if (score == null || score < 1 || score > 5) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "score must be between 1 and 5");
        }
        conversationService.rate(sessionId, score);
        publishRating(sessionId, conversation.getAgentId(), score);
        return ApiResponse.success();
    }

    @Operation(summary = "用户会话列表")
    @GetMapping("/my")
    public ApiResponse<List<Conversation>> myConversations(
            @RequestHeader(HeaderConstants.USER_ID) Long userId) {
        return ApiResponse.success(conversationService.listByCustomer(userId));
    }

    @Operation(summary = "客服会话列表")
    @GetMapping("/agent")
    public ApiResponse<List<Conversation>> agentConversations(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole,
            @RequestParam Long agentId) {
        requireStaffRole(userRole);
        Agent agent = agentRepository.findByAdminId(userId)
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.FORBIDDEN, "Agent access denied"));
        if (!agent.getId().equals(agentId)) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Agent access denied");
        }
        return ApiResponse.success(conversationService.listByAgent(agentId));
    }

    @Operation(summary = "排队列表")
    @GetMapping("/queuing")
    public ApiResponse<List<Conversation>> queuing(
            @RequestHeader(HeaderConstants.USER_ROLE) String userRole) {
        requireStaffRole(userRole);
        return ApiResponse.success(conversationService.listQueuing());
    }

    private void publishSessionClosed(String sessionId, Conversation conversation) {
        publishToParticipants(Map.of("type", "SESSION_CLOSED", "sessionId", sessionId), sessionId,
                conversation.getAgentId());
    }

    private void publishRating(String sessionId, Long agentId, Integer score) {
        if (agentId == null) return;
        publishToAgent(Map.of("type", "RATED", "sessionId", sessionId, "score", score), agentId);
    }

    private void publishToParticipants(Map<String, Object> payload, String sessionId, Long agentId) {
        String message = serialize(payload);
        sessionManager.sendToCustomer(sessionId, message);
        if (agentId != null) sessionManager.sendToAgent(agentId, message);
    }

    private void publishToAgent(Map<String, Object> payload, Long agentId) {
        sessionManager.sendToAgent(agentId, serialize(payload));
    }

    private String serialize(Map<String, Object> payload) {
        try {
            return objectMapper.writeValueAsString(payload);
        } catch (JsonProcessingException e) {
            throw new IllegalStateException("Failed to serialize customer service event", e);
        }
    }

    private Conversation requireConversationAccess(Long userId, String userRole, String sessionId) {
        Conversation conversation = findConversation(sessionId);
        if (userId.equals(conversation.getCustomerId())) return conversation;
        requireStaffRole(userRole);
        Agent agent = agentRepository.findByAdminId(userId)
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.FORBIDDEN, "Agent access denied"));
        if (!agent.getId().equals(conversation.getAgentId())) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Conversation access denied");
        }
        return conversation;
    }

    private Conversation findConversation(String sessionId) {
        if (sessionId == null || sessionId.isBlank()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "sessionId is required");
        }
        return conversationRepository.findBySessionId(sessionId)
                .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Conversation not found"));
    }

    private void requireStaffRole(String userRole) {
        if (!STAFF_ROLES.contains(userRole)) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Staff role is required");
        }
    }

    public static class CreateRequest {
        @NotNull
        public ChannelType channel;

        public Long productId;
        public Long orderId;
    }
}
