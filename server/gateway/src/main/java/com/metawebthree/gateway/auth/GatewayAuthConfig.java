package com.metawebthree.gateway.auth;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

import org.springframework.util.AntPathMatcher;
import org.springframework.util.PathMatcher;

/**
 * Gateway authentication configuration storing role-permission mappings
 * and route-based access control rules.
 */
public class GatewayAuthConfig {

    private final Map<String, Set<String>> rolePermissions = new ConcurrentHashMap<>();
    private final Map<String, List<String>> routeRoles = new ConcurrentHashMap<>();
    private final Map<String, String> routePermissionAliases = new ConcurrentHashMap<>();
    private final PathMatcher pathMatcher = new AntPathMatcher();

    public GatewayAuthConfig() {
        initializeDefaultPermissions();
    }

    private void initializeDefaultPermissions() {
        // Admin role - full access
        rolePermissions.put("ADMIN", Set.of("*"));

        // Manager role - management operations
        rolePermissions.put("MANAGER", Set.of(
            "order:read", "order:write",
            "product:read", "product:write",
            "inventory:read", "inventory:write",
            "user:read",
            "payment:read",
            "report:read"
        ));

        // Regular user role - basic operations
        rolePermissions.put("USER", Set.of(
            "order:read", "order:write",
            "product:read",
            "inventory:read",
            "user:read:own",
            "payment:read:own"
        ));

        // Merchant role - self-service operations for third-party sellers
        rolePermissions.put("MERCHANT", Set.of(
            "product:read", "product:write",
            "order:read", "order:write",
            "inventory:read",
            "promotion:read", "promotion:write",
            "payment:read:own",
            "shop:read", "shop:write"
        ));

        // Guest role - read-only public access
        rolePermissions.put("GUEST", Set.of(
            "product:read:public",
            "flash:read"
        ));

        // Define route-to-role mappings (consolidated service ids)
        routeRoles.put("/mall-user-service/admin/**", List.of("ADMIN"));
        routeRoles.put("/mall-user-service/role/**", List.of("ADMIN"));
        routeRoles.put("/mall-trade-service/admin/**", List.of("ADMIN", "MANAGER"));
        routeRoles.put("/finance-service/api/cash/**", List.of("ADMIN"));
        routeRoles.put("/mall-trade-service/**", List.of("ADMIN", "MANAGER", "USER"));
        // Public promotion storefront paths exposed to guests
        routeRoles.put("/mall-trade-service/flash/**", List.of("ADMIN", "MANAGER", "USER", "GUEST"));
        routeRoles.put("/mall-trade-service/home/**", List.of("ADMIN", "MANAGER", "USER", "GUEST"));
        routeRoles.put("/mall-trade-service/advertise/**", List.of("ADMIN", "MANAGER", "USER", "GUEST"));
        routeRoles.put("/mall-trade-service/subject/**", List.of("ADMIN", "MANAGER", "USER", "GUEST"));
        routeRoles.put("/mall-trade-service/prefrenceArea/**", List.of("ADMIN", "MANAGER", "USER", "GUEST"));
        routeRoles.put("/mall-catalog-service/admin/**", List.of("ADMIN", "MANAGER"));
        routeRoles.put("/mall-catalog-service/**", List.of("ADMIN", "MANAGER", "USER"));
        routeRoles.put("/scm-inventory-service/**", List.of("ADMIN", "MANAGER", "USER"));
        routeRoles.put("/data-pipeline/api/**", List.of("ADMIN"));
        routeRoles.put("/data-pipeline/ws/**", List.of("ADMIN"));
        routeRoles.put("/factory-service/ws/**", List.of("ADMIN", "MANAGER"));
        routeRoles.put("/platform-service/ws/cs/agent-*", List.of("ADMIN", "MANAGER"));
        routeRoles.put("/platform-service/ws/cs/**", List.of("ADMIN", "MANAGER", "USER"));
        routeRoles.put("/platform-service/cs/agent/**", List.of("ADMIN", "MANAGER"));
        routeRoles.put("/platform-service/cs/conversation/agent", List.of("ADMIN", "MANAGER"));
        routeRoles.put("/platform-service/cs/conversation/queuing", List.of("ADMIN", "MANAGER"));
        routeRoles.put("/platform-service/cs/quick-reply/**", List.of("ADMIN", "MANAGER"));
        routeRoles.put("/platform-service/cs/work-order/**", List.of("ADMIN", "MANAGER"));
        routeRoles.put("/platform-service/cs/transfer/**", List.of("ADMIN", "MANAGER"));
        routeRoles.put("/platform-service/cs/**", List.of("ADMIN", "MANAGER", "USER"));
        routeRoles.put("/blockchain-service/**", List.of("ADMIN", "MANAGER", "USER"));
        // Merchant routes
        routeRoles.put("/mall-catalog-service/merchant/**", List.of("MERCHANT"));
        routeRoles.put("/mall-trade-service/merchant/**", List.of("MERCHANT"));
        routeRoles.put("/scm-inventory-service/merchant/**", List.of("MERCHANT"));
        // Tenant routes (platform-service) — public registration excluded at gateway, management ops ADMIN-only,
        // merchant self-service for shop & user association
        routeRoles.put("/platform-service/internal/events/dlt/**", List.of("ADMIN"));
        routeRoles.put("/platform-service/notification/send", List.of("ADMIN"));
        routeRoles.put("/platform-service/tenant/*/approve", List.of("ADMIN"));
        routeRoles.put("/platform-service/tenant/*/reject", List.of("ADMIN"));
        routeRoles.put("/platform-service/tenant/*/disable", List.of("ADMIN"));
        routeRoles.put("/platform-service/tenant/admin/**", List.of("ADMIN"));
        routeRoles.put("/platform-service/tenant/merchant/**", List.of("MERCHANT"));
        routeRoles.put("/platform-service/tenant/**", List.of("ADMIN", "MERCHANT"));
        // Developer Portal (platform-service) — self-service registration & verification paths are
        // excluded from RBAC at the gateway; all management ops are admin-only
        routeRoles.put("/platform-service/developer/admin/**", List.of("ADMIN"));
        routeRoles.put("/platform-service/developer/api-keys/**", List.of("ADMIN"));
        routeRoles.put("/platform-service/developer/subscriptions/**", List.of("ADMIN"));
        routeRoles.put("/platform-service/developer/oauth/**", List.of("ADMIN"));
        routeRoles.put("/platform-service/developer/usage/**", List.of("ADMIN"));
        routeRoles.put("/platform-service/developer/billing/**", List.of("ADMIN"));
        routeRoles.put("/platform-service/developer/by-email/**", List.of("ADMIN"));
        routeRoles.put("/platform-service/developer/**", List.of("ADMIN"));

        // Permission aliases for backward compatibility
        routePermissionAliases.put("order:read:own", "order:read");
        routePermissionAliases.put("payment:read:own", "payment:read");
        routePermissionAliases.put("user:read:own", "user:read");
    }

    public boolean hasPermission(String role, String requiredPermission) {
        Set<String> permissions = rolePermissions.get(role);
        if (permissions == null) {
            return false;
        }
        // Admin has full access
        if (permissions.contains("*")) {
            return true;
        }
        // Check exact permission or wildcard
        return permissions.contains(requiredPermission) 
            || permissions.contains(requiredPermission.split(":")[0] + ":*");
    }

    public boolean hasRoleForRoute(String role, String route) {
        List<String> allowedRoles = routeRoles.get(matchRoute(route));
        if (allowedRoles == null || allowedRoles.isEmpty()) {
            return true; // No role restriction for this route
        }
        return allowedRoles.contains(role) || allowedRoles.contains("*");
    }

    private String matchRoute(String route) {
        // Find the most specific route match
        String bestMatch = null;
        for (String pattern : routeRoles.keySet()) {
            if (pathMatcher.match(pattern, route)) {
                if (bestMatch == null || pattern.length() > bestMatch.length()) {
                    bestMatch = pattern;
                }
            }
        }
        return bestMatch != null ? bestMatch : route;
    }

    public Set<String> getPermissions(String role) {
        return rolePermissions.getOrDefault(role, Set.of());
    }

    public List<String> getRouteRoles(String route) {
        return routeRoles.get(matchRoute(route));
    }

    public void addRolePermission(String role, String permission) {
        rolePermissions.computeIfAbsent(role, k -> ConcurrentHashMap.newKeySet()).add(permission);
    }

    public void addRouteRole(String route, String role) {
        routeRoles.computeIfAbsent(route, k -> new ArrayList<>()).add(role);
    }
}