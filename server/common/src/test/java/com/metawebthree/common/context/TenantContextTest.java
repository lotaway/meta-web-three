package com.metawebthree.common.context;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class TenantContextTest {

    @AfterEach
    void clearContext() {
        TenantContext.clear();
    }

    @Test
    void requireTenantIdReturnsPositiveCurrentTenant() {
        TenantContext.setTenantId(42L);

        assertEquals(42L, TenantContext.requireTenantId());
    }

    @Test
    void requireTenantIdRejectsMissingTenant() {
        assertThrows(IllegalStateException.class, TenantContext::requireTenantId);
    }

    @Test
    void requireTenantIdRejectsNonPositiveTenant() {
        TenantContext.setTenantId(0L);

        assertThrows(IllegalStateException.class, TenantContext::requireTenantId);
    }
}
