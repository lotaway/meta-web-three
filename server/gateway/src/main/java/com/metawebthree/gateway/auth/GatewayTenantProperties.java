package com.metawebthree.gateway.auth;

import java.util.HashMap;
import java.util.Map;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "gateway.tenant")
public record GatewayTenantProperties(Map<String, Long> domains) {

    public GatewayTenantProperties {
        Map<String, Long> normalizedDomains = new HashMap<>();
        if (domains != null) {
            domains.forEach((host, tenantId) -> {
                String normalizedHost = normalize(host);
                if (normalizedHost.isBlank() || tenantId == null || tenantId <= 0) {
                    throw new IllegalArgumentException("Tenant domain mappings require a hostname and positive tenant ID");
                }
                if (normalizedDomains.putIfAbsent(normalizedHost, tenantId) != null) {
                    throw new IllegalArgumentException("Duplicate normalized tenant domain: " + normalizedHost);
                }
            });
        }
        domains = Map.copyOf(normalizedDomains);
    }

    public Long resolve(String host) {
        return host == null ? null : domains.get(normalize(host));
    }

    private static String normalize(String host) {
        return host == null ? "" : host.trim().toLowerCase(java.util.Locale.ROOT).replaceFirst("\\.$", "");
    }
}
