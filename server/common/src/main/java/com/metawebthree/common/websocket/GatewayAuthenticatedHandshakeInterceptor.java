package com.metawebthree.common.websocket;

import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.common.utils.InternalTokenUtil;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpStatus;
import org.springframework.http.server.ServerHttpRequest;
import org.springframework.http.server.ServerHttpResponse;
import org.springframework.web.socket.WebSocketHandler;
import org.springframework.web.socket.server.HandshakeInterceptor;

import java.util.Map;

public class GatewayAuthenticatedHandshakeInterceptor implements HandshakeInterceptor {

    private static final Logger log = LoggerFactory.getLogger(GatewayAuthenticatedHandshakeInterceptor.class);

    private final InternalTokenUtil internalTokenUtil;

    public GatewayAuthenticatedHandshakeInterceptor(InternalTokenUtil internalTokenUtil) {
        this.internalTokenUtil = internalTokenUtil;
    }

    @Override
    public boolean beforeHandshake(ServerHttpRequest request, ServerHttpResponse response,
                                   WebSocketHandler wsHandler, Map<String, Object> attributes) {
        String internalToken = request.getHeaders().getFirst(HeaderConstants.INTERNAL_TOKEN);
        String userId = request.getHeaders().getFirst(HeaderConstants.USER_ID);

        if (internalToken == null || !internalTokenUtil.validate(internalToken)
                || userId == null || userId.isBlank()) {
            log.warn("WebSocket handshake rejected because gateway authentication headers are missing or invalid");
            response.setStatusCode(HttpStatus.UNAUTHORIZED);
            return false;
        }

        attributes.put("userId", userId);
        attributes.put("userRole", request.getHeaders().getFirst(HeaderConstants.USER_ROLE));
        attributes.put("tenantId", request.getHeaders().getFirst(HeaderConstants.TENANT_ID));
        return true;
    }

    @Override
    public void afterHandshake(ServerHttpRequest request, ServerHttpResponse response,
                               WebSocketHandler wsHandler, Exception exception) {
    }
}
