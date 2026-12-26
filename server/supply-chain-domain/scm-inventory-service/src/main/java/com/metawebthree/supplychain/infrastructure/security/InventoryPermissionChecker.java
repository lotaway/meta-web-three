package com.metawebthree.supplychain.infrastructure.security;

import com.metawebthree.common.SupplyChainPermissions;
import com.metawebthree.common.annotations.PermissionChecker;
import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.dom.interfaces.controller.DomPermissions;
import jakarta.servlet.http.HttpServletRequest;
import org.springframework.stereotype.Component;
import org.springframework.web.context.request.RequestContextHolder;
import org.springframework.web.context.request.ServletRequestAttributes;

import java.util.Set;

@Component
public class InventoryPermissionChecker implements PermissionChecker {

    private static final Set<String> ADMIN_PERMISSIONS = Set.of(
            SupplyChainPermissions.WAREHOUSE_READ,
            SupplyChainPermissions.WAREHOUSE_CREATE,
            SupplyChainPermissions.WAREHOUSE_UPDATE,
            SupplyChainPermissions.WAREHOUSE_DELETE,
            SupplyChainPermissions.INBOUND_READ,
            SupplyChainPermissions.INBOUND_CREATE,
            SupplyChainPermissions.INBOUND_CONFIRM,
            SupplyChainPermissions.INBOUND_COMPLETE,
            SupplyChainPermissions.OUTBOUND_READ,
            SupplyChainPermissions.OUTBOUND_CREATE,
            SupplyChainPermissions.OUTBOUND_CONFIRM,
            SupplyChainPermissions.OUTBOUND_COMPLETE,
            SupplyChainPermissions.INVENTORY_READ,
            SupplyChainPermissions.INVENTORY_RESERVE,
            SupplyChainPermissions.INVENTORY_CONFIRM,
            SupplyChainPermissions.INVENTORY_CANCEL,
            SupplyChainPermissions.INVENTORY_ADJUST,
            SupplyChainPermissions.SUPPLIER_READ,
            SupplyChainPermissions.SUPPLIER_CREATE,
            SupplyChainPermissions.SUPPLIER_UPDATE,
            SupplyChainPermissions.SUPPLIER_DELETE,
            SupplyChainPermissions.SUPPLIER_ASSESS,
            SupplyChainPermissions.INVENTORY_ABC_ANALYZE,
            SupplyChainPermissions.OUTBOUND_STRATEGY_READ,
            SupplyChainPermissions.OUTBOUND_STRATEGY_CREATE,
            SupplyChainPermissions.OUTBOUND_STRATEGY_UPDATE,
            SupplyChainPermissions.OUTBOUND_STRATEGY_DELETE,
            SupplyChainPermissions.OUTBOUND_ALLOCATE,
            SupplyChainPermissions.PORTAL_ORDER_READ,
            SupplyChainPermissions.PORTAL_SHIPMENT_READ,
            SupplyChainPermissions.PORTAL_SHIPMENT_CREATE,
            SupplyChainPermissions.PORTAL_SHIPMENT_UPDATE,
            SupplyChainPermissions.PORTAL_SHIPMENT_SUBMIT,
            SupplyChainPermissions.PORTAL_SHIPMENT_CONFIRM,
            SupplyChainPermissions.PORTAL_RECONCILIATION_READ,
            SupplyChainPermissions.PORTAL_RECONCILIATION_CREATE,
            SupplyChainPermissions.PORTAL_RECONCILIATION_SUBMIT,
            SupplyChainPermissions.PORTAL_RECONCILIATION_CONFIRM,
            SupplyChainPermissions.PORTAL_RECONCILIATION_REJECT,
            SupplyChainPermissions.PORTAL_RECONCILIATION_PAID,
            DomPermissions.DOM_ORDER_READ,
            DomPermissions.DOM_ORDER_CREATE,
            DomPermissions.DOM_ORDER_APPROVE,
            DomPermissions.DOM_ORDER_CANCEL,
            DomPermissions.DOM_RULE_READ,
            DomPermissions.DOM_RULE_CREATE,
            DomPermissions.DOM_RULE_UPDATE,
            DomPermissions.DOM_RULE_DELETE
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
