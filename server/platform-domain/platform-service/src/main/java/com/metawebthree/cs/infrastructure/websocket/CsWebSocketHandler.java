package com.metawebthree.cs.infrastructure.websocket;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.cs.domain.model.Agent;
import com.metawebthree.cs.domain.model.Conversation;
import com.metawebthree.cs.domain.model.enums.MessageType;
import com.metawebthree.cs.domain.repository.AgentRepository;
import com.metawebthree.cs.domain.repository.ConversationRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.socket.CloseStatus;
import org.springframework.web.socket.TextMessage;
import org.springframework.web.socket.WebSocketSession;
import org.springframework.web.socket.handler.TextWebSocketHandler;

import java.io.IOException;
import java.util.Map;
import java.util.Set;

@Component
public class CsWebSocketHandler extends TextWebSocketHandler {

    private static final Logger log = LoggerFactory.getLogger(CsWebSocketHandler.class);
    private static final Set<String> STAFF_ROLES = Set.of("ADMIN", "MANAGER");
    private static final Set<String> CUSTOMER_ROLES = Set.of("ADMIN", "MANAGER", "USER");

    private final SessionManager sessionManager;
    private final AgentRepository agentRepository;
    private final ConversationRepository conversationRepository;
    private final ObjectMapper objectMapper;

    public CsWebSocketHandler(
            SessionManager sessionManager,
            AgentRepository agentRepository,
            ConversationRepository conversationRepository,
            ObjectMapper objectMapper) {
        this.sessionManager = sessionManager;
        this.agentRepository = agentRepository;
        this.conversationRepository = conversationRepository;
        this.objectMapper = objectMapper;
    }

    @Override
    public void afterConnectionEstablished(WebSocketSession session) throws IOException {
        String userId;
        String userRole;
        try {
            userId = getUserId(session);
            userRole = getUserRole(session);
        } catch (IllegalArgumentException e) {
            closeRejectedSession(session);
            return;
        }
        String pathSessionId = getPathSessionId(session);
        if (pathSessionId.startsWith("agent-")) {
            registerAgent(session, pathSessionId, userId, userRole);
            return;
        }
        registerCustomer(session, pathSessionId, userId, userRole);
    }

    private void registerAgent(
            WebSocketSession session,
            String pathSessionId,
            String userId,
            String userRole) throws IOException {
        Long agentId = resolveAuthorizedAgentId(pathSessionId, userId, userRole);
        if (agentId == null) {
            closeRejectedSession(session);
            return;
        }
        session.getAttributes().put("agentId", agentId);
        sessionManager.registerAgent(agentId, session);
    }

    private Long resolveAuthorizedAgentId(String pathSessionId, String userId, String userRole) {
        if (!STAFF_ROLES.contains(userRole)) return null;
        Long agentId = parseAgentId(pathSessionId);
        if (agentId == null) return null;
        Agent agent = agentRepository.findById(agentId).orElse(null);
        if (agent == null || agent.getAdminId() == null || !agent.getAdminId().toString().equals(userId)) {
            return null;
        }
        return agentId;
    }

    private void registerCustomer(
            WebSocketSession session,
            String sessionId,
            String userId,
            String userRole) throws IOException {
        if (!CUSTOMER_ROLES.contains(userRole) || sessionId.isBlank()) {
            closeRejectedSession(session);
            return;
        }
        Conversation conversation = conversationRepository.findBySessionId(sessionId).orElse(null);
        if (conversation == null || conversation.getCustomerId() == null
                || !conversation.getCustomerId().toString().equals(userId)) {
            closeRejectedSession(session);
            return;
        }
        session.getAttributes().put("sessionId", sessionId);
        sessionManager.registerCustomer(sessionId, session, conversation.getAgentId());
    }

    @Override
    protected void handleTextMessage(WebSocketSession session, TextMessage message) throws IOException {
        try {
            JsonNode json = objectMapper.readTree(message.getPayload());
            String type = json.path("type").asText("");
            switch (type) {
                case "PING" -> send(session, Map.of("type", "PONG"));
                case "REGISTER_AGENT", "REGISTER_CUSTOMER" -> acknowledgeRegistration(session, json, type);
                case "SEND_MESSAGE" -> handleSendMessage(session, json);
                case "TYPING" -> handleTyping(session, json);
                case "MARK_READ" -> handleMarkRead(session, json);
                case "CLOSE_SESSION" -> handleCloseSession(session, json);
                case "RATING" -> handleRating(session, json);
                default -> send(session, Map.of("type", "ERROR", "code", "UNKNOWN_TYPE"));
            }
        } catch (Exception e) {
            log.warn("Customer service WebSocket message rejected for session {}", session.getId(), e);
            send(session, Map.of("type", "ERROR", "code", "INVALID_MESSAGE"));
        }
    }

    private void acknowledgeRegistration(WebSocketSession session, JsonNode json, String type) throws IOException {
        if ("REGISTER_AGENT".equals(type)) {
            Long agentId = getAgentId(session);
            if (agentId == null || !json.path("agentId").canConvertToLong()
                    || json.path("agentId").asLong() != agentId) {
                closeRejectedSession(session);
            }
            return;
        }
        if (getSessionId(session) == null) closeRejectedSession(session);
    }

    private void handleSendMessage(WebSocketSession session, JsonNode json) throws IOException {
        String targetSessionId = resolveTargetSessionId(session, json);
        Conversation conversation = requireAuthorizedConversation(session, targetSessionId);
        String payload = createMessagePayload(session, json, targetSessionId);
        broadcastMessage(session, conversation, targetSessionId, payload);
    }

    private String createMessagePayload(
            WebSocketSession session,
            JsonNode json,
            String targetSessionId) throws IOException {
        Long agentId = getAgentId(session);
        Long senderId = agentId == null ? Long.valueOf(getUserId(session)) : agentId;
        return objectMapper.writeValueAsString(Map.of(
                "type", "NEW_MESSAGE",
                "sessionId", targetSessionId,
                "senderType", agentId == null ? "CUSTOMER" : "AGENT",
                "senderId", senderId,
                "content", requiredText(json, "content"),
                "msgType", requiredClientMessageType(json)));
    }

    private String requiredClientMessageType(JsonNode json) {
        MessageType messageType = MessageType.valueOf(requiredText(json, "msgType"));
        if (messageType == MessageType.SYSTEM) {
            throw new IllegalArgumentException("SYSTEM messages cannot be sent by clients");
        }
        return messageType.name();
    }

    private void broadcastMessage(
            WebSocketSession session,
            Conversation conversation,
            String targetSessionId,
            String payload) {
        Long agentId = getAgentId(session);
        if (agentId == null) {
            if (conversation.getAgentId() != null) sessionManager.sendToAgent(conversation.getAgentId(), payload);
            return;
        }
        sessionManager.sendToCustomer(targetSessionId, payload);
    }

    private void handleTyping(WebSocketSession session, JsonNode json) throws IOException {
        String targetSessionId = resolveTargetSessionId(session, json);
        Conversation conversation = requireAuthorizedConversation(session, targetSessionId);
        String payload = objectMapper.writeValueAsString(Map.of(
                "type", "TYPING",
                "sessionId", targetSessionId,
                "userId", getUserId(session)));
        if (getAgentId(session) == null) {
            if (conversation.getAgentId() != null) sessionManager.sendToAgent(conversation.getAgentId(), payload);
        } else {
            sessionManager.sendToCustomer(targetSessionId, payload);
        }
    }

    private void handleMarkRead(WebSocketSession session, JsonNode json) throws IOException {
        String targetSessionId = resolveTargetSessionId(session, json);
        Conversation conversation = requireAuthorizedConversation(session, targetSessionId);
        String payload = objectMapper.writeValueAsString(Map.of(
                "type", "MARKED_READ",
                "sessionId", targetSessionId,
                "userId", getUserId(session)));
        if (getAgentId(session) == null) {
            if (conversation.getAgentId() != null) sessionManager.sendToAgent(conversation.getAgentId(), payload);
        } else {
            sessionManager.sendToCustomer(targetSessionId, payload);
        }
    }

    private void handleCloseSession(WebSocketSession session, JsonNode json) throws IOException {
        String targetSessionId = resolveTargetSessionId(session, json);
        Conversation conversation = requireAuthorizedConversation(session, targetSessionId);
        String payload = objectMapper.writeValueAsString(Map.of(
                "type", "SESSION_CLOSED",
                "sessionId", targetSessionId));
        sessionManager.sendToCustomer(targetSessionId, payload);
        if (conversation.getAgentId() != null) sessionManager.sendToAgent(conversation.getAgentId(), payload);
    }

    private void handleRating(WebSocketSession session, JsonNode json) throws IOException {
        String targetSessionId = resolveTargetSessionId(session, json);
        Conversation conversation = requireAuthorizedConversation(session, targetSessionId);
        if (getAgentId(session) != null || !json.path("score").canConvertToInt()) {
            closeRejectedSession(session);
            return;
        }
        int score = json.path("score").asInt();
        if (score < 1 || score > 5) {
            closeRejectedSession(session);
            return;
        }
        if (conversation.getAgentId() != null) {
            sendToAgent(conversation.getAgentId(), Map.of(
                    "type", "RATED",
                    "sessionId", targetSessionId,
                    "score", score));
        }
    }

    private Conversation requireAuthorizedConversation(WebSocketSession session, String sessionId) {
        if (sessionId == null || sessionId.isBlank()) throw new IllegalArgumentException("sessionId is required");
        Conversation conversation = conversationRepository.findBySessionId(sessionId)
                .orElseThrow(() -> new IllegalArgumentException("Conversation not found"));
        Long agentId = getAgentId(session);
        String userId = getUserId(session);
        if (agentId != null && agentId.equals(conversation.getAgentId())) return conversation;
        if (agentId == null && conversation.getCustomerId() != null
                && conversation.getCustomerId().toString().equals(userId)) return conversation;
        throw new IllegalArgumentException("Conversation access denied");
    }

    private String resolveTargetSessionId(WebSocketSession session, JsonNode json) {
        if (getAgentId(session) == null) return getSessionId(session);
        String targetSessionId = json.path("targetSession").asText("");
        if (targetSessionId.isBlank()) targetSessionId = json.path("sessionId").asText("");
        return targetSessionId;
    }

    private String requiredText(JsonNode json, String field) {
        String value = json.path(field).asText("").trim();
        if (value.isEmpty()) throw new IllegalArgumentException(field + " is required");
        return value;
    }

    private void send(WebSocketSession session, Map<String, Object> payload) throws IOException {
        if (session.isOpen()) session.sendMessage(new TextMessage(objectMapper.writeValueAsString(payload)));
    }

    private void sendToAgent(Long agentId, Map<String, Object> payload) throws IOException {
        WebSocketSession session = sessionManager.findAgentSession(agentId);
        if (session != null && session.isOpen()) send(session, payload);
    }

    private String getPathSessionId(WebSocketSession session) {
        String path = session.getUri() == null ? "" : session.getUri().getPath();
        if (path == null || path.isBlank()) return "";
        int separator = path.lastIndexOf('/');
        return separator < 0 ? path : path.substring(separator + 1);
    }

    private String getUserId(WebSocketSession session) {
        Object userId = session.getAttributes().get("userId");
        if (!(userId instanceof String value) || value.isBlank()) {
            throw new IllegalArgumentException("Authenticated user ID is missing");
        }
        return value;
    }

    private String getUserRole(WebSocketSession session) {
        Object userRole = session.getAttributes().get("userRole");
        return userRole instanceof String value ? value : "";
    }

    private Long getAgentId(WebSocketSession session) {
        Object agentId = session.getAttributes().get("agentId");
        return agentId instanceof Long value ? value : null;
    }

    private String getSessionId(WebSocketSession session) {
        Object sessionId = session.getAttributes().get("sessionId");
        return sessionId instanceof String value ? value : null;
    }

    private Long parseAgentId(String pathSessionId) {
        try {
            long agentId = Long.parseLong(pathSessionId.substring("agent-".length()));
            return agentId > 0 ? agentId : null;
        } catch (NumberFormatException | IndexOutOfBoundsException e) {
            return null;
        }
    }

    private void closeRejectedSession(WebSocketSession session) throws IOException {
        session.close(CloseStatus.POLICY_VIOLATION);
    }

    @Override
    public void afterConnectionClosed(WebSocketSession session, CloseStatus status) {
        sessionManager.remove(session);
    }

    @Override
    public void handleTransportError(WebSocketSession session, Throwable exception) throws Exception {
        log.warn("Customer service WebSocket transport failed for session {}", session.getId(), exception);
        sessionManager.remove(session);
        if (session.isOpen()) session.close(CloseStatus.SERVER_ERROR);
    }
}
