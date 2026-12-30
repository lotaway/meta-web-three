package com.metawebthree.digitaltwin.interfaces.websocket;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.lang.reflect.Field;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.ConcurrentHashMap;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.springframework.web.socket.CloseStatus;
import org.springframework.web.socket.WebSocketSession;

class DigitalTwinWebSocketHandlerTest {

    private final DigitalTwinWebSocketHandler handler = new DigitalTwinWebSocketHandler();

    @AfterEach
    void shutdown() {
        handler.shutdown();
    }

    @Test
    void closedSession_shouldCancelHeartbeatAndRemoveSession() throws Exception {
        WebSocketSession session = session("session-1");

        handler.afterConnectionEstablished(session);
        assertEquals(1, heartbeatTasks().size());

        handler.afterConnectionClosed(session, CloseStatus.NORMAL);

        assertEquals(0, heartbeatTasks().size());
        assertEquals(0, handler.getActiveSessionCount());
    }

    @Test
    void transportError_shouldCancelHeartbeatAndRemoveSession() throws Exception {
        WebSocketSession session = session("session-2");

        handler.afterConnectionEstablished(session);
        handler.handleTransportError(session, new IllegalStateException("transport failed"));

        assertEquals(0, heartbeatTasks().size());
        assertEquals(0, handler.getActiveSessionCount());
    }

    @SuppressWarnings("unchecked")
    private Map<String, ScheduledFuture<?>> heartbeatTasks() throws Exception {
        Field field = DigitalTwinWebSocketHandler.class.getDeclaredField("heartbeatTasks");
        field.setAccessible(true);
        return (ConcurrentHashMap<String, ScheduledFuture<?>>) field.get(handler);
    }

    private WebSocketSession session(String id) {
        WebSocketSession session = mock(WebSocketSession.class);
        when(session.getId()).thenReturn(id);
        when(session.getAttributes()).thenReturn(new HashMap<>(Map.of("userId", "user-1", "userRole", "ADMIN")));
        when(session.isOpen()).thenReturn(true);
        return session;
    }
}
