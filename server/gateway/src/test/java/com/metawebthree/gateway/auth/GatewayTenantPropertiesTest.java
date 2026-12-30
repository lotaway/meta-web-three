package com.metawebthree.gateway.auth;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Map;

import org.junit.jupiter.api.Test;

class GatewayTenantPropertiesTest {

    @Test
    void resolvesHostCaseInsensitivelyAndWithoutTrailingDot() {
        GatewayTenantProperties properties = new GatewayTenantProperties(Map.of("Shop.Example.com", 9L));

        assertEquals(9L, properties.resolve("shop.example.com."));
    }

    @Test
    void returnsNullForUnmappedHost() {
        GatewayTenantProperties properties = new GatewayTenantProperties(Map.of());

        assertNull(properties.resolve("unknown.example.com"));
    }

    @Test
    void rejectsNonPositiveTenantIds() {
        assertThrows(IllegalArgumentException.class,
                () -> new GatewayTenantProperties(Map.of("shop.example.com", 0L)));
    }

    @Test
    void rejectsDomainsThatCollideAfterNormalization() {
        assertThrows(IllegalArgumentException.class,
                () -> new GatewayTenantProperties(Map.of("shop.example.com", 9L, "SHOP.EXAMPLE.COM.", 10L)));
    }
}
