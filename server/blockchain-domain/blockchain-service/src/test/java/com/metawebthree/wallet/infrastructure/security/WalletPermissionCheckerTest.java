package com.metawebthree.wallet.infrastructure.security;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.metawebthree.common.annotations.RequirePermission;
import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.wallet.domain.model.WalletPermission;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import com.metawebthree.wallet.interfaces.admin.WalletAdminController;
import org.springframework.mock.web.MockHttpServletRequest;
import org.springframework.web.context.request.RequestContextHolder;
import org.springframework.web.context.request.ServletRequestAttributes;

class WalletPermissionCheckerTest {

    private final WalletPermissionChecker checker = new WalletPermissionChecker();

    @AfterEach
    void clearRequest() {
        RequestContextHolder.resetRequestAttributes();
    }

    @Test
    void admin_shouldAccessAdminPermission() {
        setRole("ADMIN");

        assertTrue(checker.hasPermission(1L, WalletPermission.WALLET_ADMIN));
    }

    @Test
    void user_shouldNotAccessAdminPermission() {
        setRole("USER");

        assertFalse(checker.hasPermission(1L, WalletPermission.WALLET_ADMIN));
        assertTrue(checker.hasPermission(1L, WalletPermission.WALLET_READ));
    }

    @Test
    void missingOrUnknownRole_shouldDenyPermission() {
        assertFalse(checker.hasPermission(1L, WalletPermission.WALLET_ADMIN));
        setRole("UNKNOWN");
        assertFalse(checker.hasPermission(1L, WalletPermission.WALLET_READ));
    }

    @Test
    void everyAdminEndpoint_shouldRequireWalletAdminPermission() {
        for (var method : WalletAdminController.class.getDeclaredMethods()) {
            if (!java.lang.reflect.Modifier.isPublic(method.getModifiers())) continue;
            RequirePermission permission = method.getAnnotation(RequirePermission.class);
            assertNotNull(permission, method.getName());
            assertEquals(WalletPermission.WALLET_ADMIN, permission.value(), method.getName());
        }
    }

    private void setRole(String role) {
        MockHttpServletRequest request = new MockHttpServletRequest();
        request.addHeader(HeaderConstants.USER_ROLE, role);
        RequestContextHolder.setRequestAttributes(new ServletRequestAttributes(request));
    }
}
