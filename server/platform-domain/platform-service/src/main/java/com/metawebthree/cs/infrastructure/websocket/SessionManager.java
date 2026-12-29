package com.metawebthree.cs.infrastructure.websocket;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.web.socket.TextMessage;
import org.springframework.web.socket.WebSocketSession;
import org.springframework.web.socket.handler.ConcurrentWebSocketSessionDecorator;

import java.io.IOException;
import java.util.concurrent.ConcurrentHashMap;

public class SessionManager {

    private static final Logger log = LoggerFactory.getLogger(SessionManager.class);
    private static final int SEND_TIME_LIMIT_MS = 5000;
    private static final int SEND_BUFFER_SIZE_LIMIT_BYTES = 65536;

    private final ConcurrentHashMap<String, WebSocketSession> agentConnections = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, WebSocketSession> customerConnections = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, String> sessionKeys = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, Long> customerToAgentMap = new ConcurrentHashMap<>();

    public void registerAgent(Long agentId, WebSocketSession session) {
        if (agentId == null || agentId <= 0) throw new IllegalArgumentException("agentId must be positive");
        String key = "agent:" + agentId;
        WebSocketSession safeSession = decorate(session);
        WebSocketSession existing = agentConnections.put(key, safeSession);
        sessionKeys.put(session.getId(), key);
        closeReplacedSession(existing, session.getId(), key);
    }

    public void registerCustomer(String sessionId, WebSocketSession session, Long agentId) {
        if (sessionId == null || sessionId.isBlank()) throw new IllegalArgumentException("sessionId is required");
        String key = "customer:" + sessionId;
        WebSocketSession safeSession = decorate(session);
        WebSocketSession existing = customerConnections.put(key, safeSession);
        sessionKeys.put(session.getId(), key);
        if (agentId == null) customerToAgentMap.remove(sessionId);
        else customerToAgentMap.put(sessionId, agentId);
        closeReplacedSession(existing, session.getId(), key);
    }

    public void registerCustomer(String sessionId, WebSocketSession session) {
        registerCustomer(sessionId, session, null);
    }

    public Long findAgentIdBySessionId(String sessionId) {
        return customerToAgentMap.get(sessionId);
    }

    public void mapCustomerToAgent(String sessionId, Long agentId) {
        if (sessionId == null || sessionId.isBlank() || agentId == null || agentId <= 0) {
            throw new IllegalArgumentException("sessionId and positive agentId are required");
        }
        customerToAgentMap.put(sessionId, agentId);
    }

    public void remove(WebSocketSession session) {
        String key = sessionKeys.remove(session.getId());
        if (key == null) return;
        if (key.startsWith("agent:")) {
            removeCurrent(agentConnections, key, session);
            return;
        }
        if (key.startsWith("customer:")) {
            String sessionId = key.substring("customer:".length());
            if (removeCurrent(customerConnections, key, session)) customerToAgentMap.remove(sessionId);
        }
    }

    public WebSocketSession findAgentSession(Long agentId) {
        return agentConnections.get("agent:" + agentId);
    }

    public WebSocketSession findCustomerSession(String sessionId) {
        return customerConnections.get("customer:" + sessionId);
    }

    public void sendToAgent(Long agentId, String message) {
        send(agentConnections, "agent:" + agentId, message);
    }

    public void sendToCustomer(String sessionId, String message) {
        send(customerConnections, "customer:" + sessionId, message);
    }

    public int onlineAgentCount() {
        return agentConnections.size();
    }

    private WebSocketSession decorate(WebSocketSession session) {
        return new ConcurrentWebSocketSessionDecorator(
                session, SEND_TIME_LIMIT_MS, SEND_BUFFER_SIZE_LIMIT_BYTES);
    }

    private void closeReplacedSession(WebSocketSession existing, String currentSessionId, String key) {
        if (existing == null || existing.getId().equals(currentSessionId)) return;
        try {
            existing.close();
        } catch (IOException e) {
            log.warn("Failed to close replaced WebSocket session for {}", key, e);
        }
    }

    private boolean removeCurrent(
            ConcurrentHashMap<String, WebSocketSession> connections,
            String key,
            WebSocketSession session) {
        WebSocketSession current = connections.get(key);
        return current != null && current.getId().equals(session.getId())
                && connections.remove(key, current);
    }

    private void send(
            ConcurrentHashMap<String, WebSocketSession> connections,
            String key,
            String message) {
        WebSocketSession session = connections.get(key);
        if (session == null || !session.isOpen()) return;
        try {
            session.sendMessage(new TextMessage(message));
        } catch (IOException | RuntimeException e) {
            log.warn("Failed to send WebSocket message to {}", key, e);
            if (connections.remove(key, session)) {
                if (key.startsWith("customer:")) {
                    customerToAgentMap.remove(key.substring("customer:".length()));
                }
                sessionKeys.remove(session.getId(), key);
            }
            closeSession(session, key);
        }
    }

    private void closeSession(WebSocketSession session, String key) {
        try {
            if (session.isOpen()) session.close();
        } catch (IOException e) {
            log.warn("Failed to close WebSocket session for {}", key, e);
        }
    }
}
