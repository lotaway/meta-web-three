package com.metawebthree.supplychain.infrastructure.security;

import com.metawebthree.common.SupplyChainPermissions;
import com.metawebthree.common.annotations.PermissionChecker;
import com.metawebthree.common.constants.HeaderConstants;
import jakarta.servlet.http.HttpServletRequest;
import org.springframework.stereotype.Component;
import org.springframework.web.context.request.RequestContextHolder;
import org.springframework.web.context.request.ServletRequestAttributes;

import java.util.Set;

@Component
public class LogisticsPermissionChecker implements PermissionChecker {

    private static final Set<String> ADMIN_PERMISSIONS = Set.of(
            SupplyChainPermissions.PROCUREMENT_READ,
            SupplyChainPermissions.PROCUREMENT_CREATE,
            SupplyChainPermissions.PROCUREMENT_UPDATE,
            SupplyChainPermissions.PROCUREMENT_APPROVE,
            SupplyChainPermissions.PROCUREMENT_REJECT,
            SupplyChainPermissions.RMA_READ,
            SupplyChainPermissions.RMA_CREATE,
            SupplyChainPermissions.RMA_UPDATE,
            SupplyChainPermissions.RMA_CANCEL,
            SupplyChainPermissions.RMA_ADMIN
    );

    @Override
    public boolean hasPermission(Long userId, String permission) {
        if (!ADMIN_PERMISSIONS.contains(permission)) {
            return false;
        }
        ServletRequestAttributes attributes = (ServletRequestAttributes) RequestContextHolder.getRequestAttributes();
        if (attributes == null) {
            return false;
        }
        HttpServletRequest request = attributes.getRequest();
        return "ADMIN".equalsIgnoreCase(request.getHeader(HeaderConstants.USER_ROLE));
    }
}
