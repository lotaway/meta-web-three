package com.metawebthree.finance.infrastructure.security;

import com.metawebthree.common.ERPPermissions;
import com.metawebthree.common.annotations.PermissionChecker;
import com.metawebthree.common.constants.HeaderConstants;
import jakarta.servlet.http.HttpServletRequest;
import org.springframework.stereotype.Component;
import org.springframework.web.context.request.RequestContextHolder;
import org.springframework.web.context.request.ServletRequestAttributes;

import java.util.Set;

@Component
public class FinancePermissionChecker implements PermissionChecker {

    private static final Set<String> ADMIN_PERMISSIONS = Set.of(
            ERPPermissions.ACCOUNT_READ,
            ERPPermissions.ACCOUNT_CREATE,
            ERPPermissions.ACCOUNT_UPDATE,
            ERPPermissions.ACCOUNT_DELETE,
            ERPPermissions.ACCOUNT_SUBJECT_READ,
            ERPPermissions.ACCOUNT_SUBJECT_CREATE,
            ERPPermissions.ACCOUNT_SUBJECT_UPDATE,
            ERPPermissions.ACCOUNT_SUBJECT_DELETE,
            ERPPermissions.VOUCHER_READ,
            ERPPermissions.VOUCHER_CREATE,
            ERPPermissions.VOUCHER_APPROVE,
            ERPPermissions.VOUCHER_DELETE,
            ERPPermissions.REPORT_READ,
            ERPPermissions.REPORT_EXPORT,
            ERPPermissions.INVOICE_READ,
            ERPPermissions.INVOICE_CREATE,
            ERPPermissions.INVOICE_ISSUE,
            ERPPermissions.INVOICE_PRINT,
            ERPPermissions.INVOICE_VOID,
            ERPPermissions.INVOICE_RED_FLUSH,
            ERPPermissions.INVOICE_DELETE,
            ERPPermissions.SETTLEMENT_READ,
            ERPPermissions.SETTLEMENT_CREATE,
            ERPPermissions.SETTLEMENT_CONFIRM,
            ERPPermissions.SETTLEMENT_PROCESS,
            ERPPermissions.SETTLEMENT_COMPLETE,
            ERPPermissions.SETTLEMENT_FAIL,
            ERPPermissions.SETTLEMENT_CANCEL,
            ERPPermissions.SETTLEMENT_REFUND,
            ERPPermissions.SALES_REPORT_READ,
            ERPPermissions.SALES_REPORT_CREATE,
            ERPPermissions.SALES_REPORT_EXPORT,
            ERPPermissions.INVENTORY_REPORT_READ,
            ERPPermissions.INVENTORY_REPORT_CREATE,
            ERPPermissions.INVENTORY_REPORT_EXPORT,
            ERPPermissions.FINANCIAL_REPORT_READ,
            ERPPermissions.FINANCIAL_REPORT_CREATE,
            ERPPermissions.FINANCIAL_REPORT_EXPORT
    );

    @Override
    public boolean hasPermission(Long userId, String permission) {
        return isAdmin() && ADMIN_PERMISSIONS.contains(permission);
    }

    private boolean isAdmin() {
        ServletRequestAttributes attributes = (ServletRequestAttributes) RequestContextHolder.getRequestAttributes();
        if (attributes == null) {
            return false;
        }
        HttpServletRequest request = attributes.getRequest();
        String role = request.getHeader(HeaderConstants.USER_ROLE);
        return "ADMIN".equalsIgnoreCase(role);
    }
}
