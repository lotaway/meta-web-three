package com.metawebthree.common.context;

public class TenantContext {
    private static final ThreadLocal<Long> CURRENT_TENANT = new ThreadLocal<>();

    public static void setTenantId(Long tenantId) {
        CURRENT_TENANT.set(tenantId);
    }

    public static Long getTenantId() {
        return CURRENT_TENANT.get();
    }

    public static long requireTenantId() {
        Long tenantId = CURRENT_TENANT.get();
        if (tenantId == null || tenantId <= 0) {
            throw new IllegalStateException("Tenant context is required for tenant-scoped database access");
        }
        return tenantId;
    }

    public static void clear() {
        CURRENT_TENANT.remove();
    }
}
