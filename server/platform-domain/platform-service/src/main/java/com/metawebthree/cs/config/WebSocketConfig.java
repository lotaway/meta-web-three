package com.metawebthree.cs.config;

import com.metawebthree.common.utils.InternalTokenUtil;
import com.metawebthree.common.websocket.GatewayAuthenticatedHandshakeInterceptor;
import com.metawebthree.cs.infrastructure.websocket.CsWebSocketHandler;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.socket.server.standard.ServerEndpointExporter;
import org.springframework.web.socket.config.annotation.EnableWebSocket;
import org.springframework.web.socket.config.annotation.WebSocketConfigurer;
import org.springframework.web.socket.config.annotation.WebSocketHandlerRegistry;

@Configuration
@EnableWebSocket
public class WebSocketConfig implements WebSocketConfigurer {

    private final CsWebSocketHandler handler;
    private final GatewayAuthenticatedHandshakeInterceptor handshakeInterceptor;

    public WebSocketConfig(CsWebSocketHandler handler, InternalTokenUtil internalTokenUtil) {
        this.handler = handler;
        this.handshakeInterceptor = new GatewayAuthenticatedHandshakeInterceptor(internalTokenUtil);
    }

    @Bean
    public ServerEndpointExporter serverEndpointExporter() {
        return new ServerEndpointExporter();
    }

    @Override
    public void registerWebSocketHandlers(WebSocketHandlerRegistry registry) {
        registry.addHandler(handler, "/ws/cs/**")
                .addInterceptors(handshakeInterceptor);
    }
}
