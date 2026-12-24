package com.metaweb.datasource.pipeline.websocket;

import com.metawebthree.common.utils.InternalTokenUtil;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.socket.config.annotation.EnableWebSocket;
import org.springframework.web.socket.config.annotation.WebSocketConfigurer;
import org.springframework.web.socket.config.annotation.WebSocketHandlerRegistry;

@Configuration
@EnableWebSocket
public class DashboardWebSocketConfig implements WebSocketConfigurer {

    private final DashboardWebSocketHandler dashboardWebSocketHandler;
    private final InternalTokenUtil internalTokenUtil;

    @Value("${data-pipeline.websocket.allowed-origins:}")
    private String allowedOrigins;

    public DashboardWebSocketConfig(DashboardWebSocketHandler dashboardWebSocketHandler, InternalTokenUtil internalTokenUtil) {
        this.dashboardWebSocketHandler = dashboardWebSocketHandler;
        this.internalTokenUtil = internalTokenUtil;
    }

    @Override
    public void registerWebSocketHandlers(WebSocketHandlerRegistry registry) {
        var registration = registry.addHandler(dashboardWebSocketHandler, "/ws/dashboard")
                .addInterceptors(new DashboardAuthHandshakeInterceptor(internalTokenUtil));
        if (allowedOrigins != null && !allowedOrigins.isBlank()) {
            registration.setAllowedOrigins(allowedOrigins.split(","));
        } else {
            registration.setAllowedOrigins();
        }
    }
}
