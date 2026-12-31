package com.metawebthree.gateway.auth;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class GatewayAuthConfigTest {

    private final GatewayAuthConfig config = new GatewayAuthConfig();

    @Test
    void dltReplayRoute_shouldAllowOnlyAdmin() {
        String route = "/platform-service/internal/events/dlt/replay";

        assertTrue(config.hasRoleForRoute("ADMIN", route));
        assertFalse(config.hasRoleForRoute("MANAGER", route));
        assertFalse(config.hasRoleForRoute("USER", route));
        assertFalse(config.hasRoleForRoute("MERCHANT", route));
        assertFalse(config.hasRoleForRoute("GUEST", route));
    }

    @Test
    void digitalTwinWebSocketRoute_shouldAllowOnlyAdminAndManager() {
        String route = "/factory-service/ws/digital-twin";

        assertTrue(config.hasRoleForRoute("ADMIN", route));
        assertTrue(config.hasRoleForRoute("MANAGER", route));
        assertFalse(config.hasRoleForRoute("USER", route));
        assertFalse(config.hasRoleForRoute("MERCHANT", route));
        assertFalse(config.hasRoleForRoute("GUEST", route));
    }
}
