package com.metawebthree.wallet.infrastructure.security;

import com.metawebthree.common.annotations.PermissionChecker;
import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.wallet.domain.model.WalletPermission;
import jakarta.servlet.http.HttpServletRequest;
import org.springframework.stereotype.Component;
import org.springframework.web.context.request.RequestContextHolder;
import org.springframework.web.context.request.ServletRequestAttributes;

import java.util.Set;

@Component
public class WalletPermissionChecker implements PermissionChecker {

    private static final Set<String> USER_PERMISSIONS = Set.of(
            WalletPermission.WALLET_CREATE,
            WalletPermission.WALLET_READ,
            WalletPermission.WALLET_DEPOSIT,
            WalletPermission.WALLET_WITHDRAW
    );

    private static final Set<String> ADMIN_PERMISSIONS = Set.of(
            WalletPermission.WALLET_CREATE,
            WalletPermission.WALLET_READ,
            WalletPermission.WALLET_DEPOSIT,
            WalletPermission.WALLET_WITHDRAW,
            WalletPermission.WALLET_ADMIN
    );

    @Override
    public boolean hasPermission(Long userId, String permission) {
        String role = getRole();
        if ("ADMIN".equals(role)) {
            return ADMIN_PERMISSIONS.contains(permission);
        }
        return "USER".equals(role) && USER_PERMISSIONS.contains(permission);
    }

    private String getRole() {
        ServletRequestAttributes attributes = (ServletRequestAttributes) RequestContextHolder.getRequestAttributes();
        if (attributes == null) {
            return null;
        }
        HttpServletRequest request = attributes.getRequest();
        String role = request.getHeader(HeaderConstants.USER_ROLE);
        return role == null ? null : role.trim().toUpperCase();
    }
}
