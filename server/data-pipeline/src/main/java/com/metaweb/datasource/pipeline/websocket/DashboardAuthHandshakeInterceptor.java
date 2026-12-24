package com.metaweb.datasource.pipeline.websocket;

import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.common.utils.InternalTokenUtil;
import org.springframework.http.HttpStatus;
import org.springframework.http.server.ServerHttpRequest;
import org.springframework.http.server.ServerHttpResponse;
import org.springframework.web.socket.WebSocketHandler;
import org.springframework.web.socket.server.HandshakeInterceptor;

import java.util.Map;

public class DashboardAuthHandshakeInterceptor implements HandshakeInterceptor {

    private final InternalTokenUtil internalTokenUtil;

    public DashboardAuthHandshakeInterceptor(InternalTokenUtil internalTokenUtil) {
        this.internalTokenUtil = internalTokenUtil;
    }

    @Override
    public boolean beforeHandshake(ServerHttpRequest request, ServerHttpResponse response,
                                   WebSocketHandler wsHandler, Map<String, Object> attributes) {
        String internalToken = request.getHeaders().getFirst(HeaderConstants.INTERNAL_TOKEN);
        String userId = request.getHeaders().getFirst(HeaderConstants.USER_ID);

        if (internalToken == null || !internalTokenUtil.validate(internalToken)
                || userId == null || userId.isBlank()) {
            response.setStatusCode(HttpStatus.UNAUTHORIZED);
            return false;
        }

        attributes.put("userId", userId);
        attributes.put("userRole", request.getHeaders().getFirst(HeaderConstants.USER_ROLE));
        return true;
    }

    @Override
    public void afterHandshake(ServerHttpRequest request, ServerHttpResponse response,
                               WebSocketHandler wsHandler, Exception exception) {
    }
}
