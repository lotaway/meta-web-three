package com.metawebthree.digitaltwin.interfaces.websocket;

import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.common.utils.InternalTokenUtil;
import org.springframework.http.HttpStatus;
import org.springframework.http.server.ServerHttpRequest;
import org.springframework.http.server.ServerHttpResponse;
import org.springframework.web.socket.WebSocketHandler;

import java.util.Map;
import com.metawebthree.common.websocket.GatewayAuthenticatedHandshakeInterceptor;

public class DigitalTwinAuthHandshakeInterceptor extends GatewayAuthenticatedHandshakeInterceptor {

    public DigitalTwinAuthHandshakeInterceptor(InternalTokenUtil internalTokenUtil) {
        super(internalTokenUtil);
    }

    @Override
    public boolean beforeHandshake(ServerHttpRequest request, ServerHttpResponse response,
                                   WebSocketHandler wsHandler, Map<String, Object> attributes) {
        if (!super.beforeHandshake(request, response, wsHandler, attributes)) {
            return false;
        }
        String role = request.getHeaders().getFirst(HeaderConstants.USER_ROLE);
        if (!"ADMIN".equals(role) && !"MANAGER".equals(role)) {
            response.setStatusCode(HttpStatus.FORBIDDEN);
            return false;
        }
        return true;
    }
}
