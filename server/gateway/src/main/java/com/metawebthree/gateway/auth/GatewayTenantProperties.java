package com.metawebthree.gateway.auth;

import java.util.Map;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "gateway.tenant")
public record GatewayTenantProperties(Map<String, Long> domains) {

    public GatewayTenantProperties {
        domains = domains == null ? Map.of() : domains.entrySet().stream()
                .collect(java.util.stream.Collectors.toUnmodifiableMap(
                        entry -> normalize(entry.getKey()),
                        Map.Entry::getValue));
        if (domains.values().stream().anyMatch(id -> id == null || id <= 0)) {
            throw new IllegalArgumentException("Tenant domain mappings must use positive tenant IDs");
        }
    }

    public Long resolve(String host) {
        return host == null ? null : domains.get(normalize(host));
    }

    private static String normalize(String host) {
        return host == null ? "" : host.trim().toLowerCase(java.util.Locale.ROOT).replaceFirst("\\.$", "");
    }
}
