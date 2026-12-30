package com.metawebthree.Filters;

import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.Map;

import org.springframework.cloud.gateway.filter.GatewayFilterChain;
import org.springframework.cloud.gateway.filter.GlobalFilter;
import org.springframework.core.io.buffer.DataBuffer;
import org.springframework.core.Ordered;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.server.reactive.ServerHttpRequest;
import org.springframework.http.server.reactive.ServerHttpResponse;
import org.springframework.stereotype.Component;
import org.springframework.util.AntPathMatcher;
import org.springframework.web.server.ServerWebExchange;
import org.springframework.web.util.UriComponentsBuilder;

import com.metawebthree.common.constants.RequestHeaderKeys;
import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.common.utils.InternalTokenUtil;
import com.metawebthree.gateway.auth.GatewayAuthProperties;
import com.metawebthree.gateway.auth.GatewayTenantProperties;
import com.metawebthree.gateway.auth.UserTokenClaims;
import com.metawebthree.gateway.auth.UserTokenValidator;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;

import reactor.core.publisher.Mono;

@Component
public class UserAuthFilter implements GlobalFilter, Ordered {

    private final UserTokenValidator tokenValidator;
    private final GatewayAuthProperties authProperties;
    private final GatewayTenantProperties tenantProperties;
    private final ObjectMapper objectMapper;
    private final AntPathMatcher pathMatcher;
    private final InternalTokenUtil internalTokenUtil;

    private static final String WS_TOKEN_QUERY_PARAM = "token";
    private static final String UPGRADE_HEADER = "Upgrade";

    UserAuthFilter(UserTokenValidator tokenValidator, GatewayAuthProperties authProperties, GatewayTenantProperties tenantProperties, ObjectMapper objectMapper, InternalTokenUtil internalTokenUtil) {
        this.tokenValidator = tokenValidator;
        this.authProperties = authProperties;
        this.tenantProperties = tenantProperties;
        this.objectMapper = objectMapper;
        this.pathMatcher = new AntPathMatcher();
        this.internalTokenUtil = internalTokenUtil;
    }

    @Override
    public Mono<Void> filter(ServerWebExchange exchange, GatewayFilterChain chain) {
        exchange = stripUntrustedHeaders(exchange);
        Long hostTenantId = resolveHostTenantId(exchange);
        if (shouldSkipAuthentication(exchange.getRequest().getPath().value())) {
            return chain.filter(addTenantHeader(addInternalToken(exchange, false), hostTenantId));
        }
        String authHeader = exchange.getRequest().getHeaders().getFirst(authProperties.authorizationHeader());
        String token = resolveToken(authHeader);
        boolean wsQueryToken = false;
        if (token == null && isWebSocketUpgrade(exchange)) {
            // A browser WebSocket handshake cannot set an Authorization header.
            // Accept the same JWT as a query parameter, but only for upgrades.
            token = exchange.getRequest().getQueryParams().getFirst(WS_TOKEN_QUERY_PARAM);
            wsQueryToken = true;
        }
        if (token == null || token.isBlank()) {
            return writeUnauthorized(exchange, "AUTH_HEADER_INVALID");
        }
        UserTokenClaims tokenClaims = tokenValidator.validate(token);
        if (tokenClaims == null) {
            return writeUnauthorized(exchange, "AUTH_TOKEN_INVALID");
        }
        if (hostTenantId != null && tokenClaims.tenantId() != null && !hostTenantId.equals(tokenClaims.tenantId())) {
            return writeForbidden(exchange, "TENANT_DOMAIN_MISMATCH");
        }
        Long tenantId = tokenClaims.tenantId() != null ? tokenClaims.tenantId() : hostTenantId;
        if (wsQueryToken) {
            // Promote the query token to a header so addInternalToken() records
            // X-Original-Token, then strip it from the forwarded URI so the JWT
            // never reaches downstream access logs.
            exchange = withBearerToken(removeWsQueryToken(exchange), token);
        }
        return chain.filter(addUserHeaders(addInternalToken(exchange, true), tokenClaims, tenantId));
    }

    private boolean isWebSocketUpgrade(ServerWebExchange exchange) {
        String upgrade = exchange.getRequest().getHeaders().getFirst(UPGRADE_HEADER);
        return upgrade != null && upgrade.equalsIgnoreCase("websocket");
    }

    private ServerWebExchange withBearerToken(ServerWebExchange exchange, String token) {
        ServerHttpRequest request = exchange.getRequest().mutate()
                .headers(h -> h.set(authProperties.authorizationHeader(), authProperties.tokenPrefix() + token))
                .build();
        return exchange.mutate().request(request).build();
    }

    private ServerWebExchange removeWsQueryToken(ServerWebExchange exchange) {
        ServerHttpRequest request = exchange.getRequest();
        URI uri = request.getURI();
        if (uri.getRawQuery() == null || !uri.getRawQuery().contains(WS_TOKEN_QUERY_PARAM + "=")) {
            return exchange;
        }
        URI cleaned = UriComponentsBuilder.fromUri(uri)
                .replaceQueryParam(WS_TOKEN_QUERY_PARAM)
                .build(true)
                .toUri();
        return exchange.mutate().request(request.mutate().uri(cleaned).build()).build();
    }

    private boolean shouldSkipAuthentication(String path) {
        if (!path.startsWith(authProperties.protectedPathPrefix())) {
            return true;
        }
        return authProperties.excludedPathPatterns().stream().anyMatch(pattern -> pathMatcher.match(pattern, path))
                || authProperties.excludedPathKeywords().stream().anyMatch(path::contains);
    }

    private String resolveToken(String authHeader) {
        if (authHeader == null) {
            return null;
        }
        String tokenPrefix = authProperties.tokenPrefix();
        if (!authHeader.startsWith(tokenPrefix)) {
            return null;
        }
        return authHeader.substring(tokenPrefix.length());
    }

    private ServerWebExchange stripUntrustedHeaders(ServerWebExchange exchange) {
        ServerHttpRequest request = exchange.getRequest().mutate()
                .headers(h -> {
                    h.remove(RequestHeaderKeys.USER_ID.getValue());
                    h.remove(RequestHeaderKeys.USER_NAME.getValue());
                    h.remove(RequestHeaderKeys.USER_ROLE.getValue());
                    h.remove(RequestHeaderKeys.TENANT_ID.getValue());
                    h.remove(HeaderConstants.INTERNAL_TOKEN);
                    h.remove(HeaderConstants.ORIGINAL_TOKEN);
                })
                .build();
        return exchange.mutate().request(request).build();
    }

    private ServerWebExchange addInternalToken(ServerWebExchange exchange, boolean includeOriginalToken) {
        String originalAuthorization = includeOriginalToken
                ? exchange.getRequest().getHeaders().getFirst(authProperties.authorizationHeader())
                : null;
        ServerHttpRequest request = exchange.getRequest().mutate()
                .headers(h -> {
                    h.remove(authProperties.authorizationHeader());
                    h.set(HeaderConstants.INTERNAL_TOKEN, internalTokenUtil.generate());
                    if (originalAuthorization == null) {
                        h.remove(HeaderConstants.ORIGINAL_TOKEN);
                    } else {
                        h.set(HeaderConstants.ORIGINAL_TOKEN, originalAuthorization);
                    }
                })
                .build();
        return exchange.mutate().request(request).build();
    }

    private Long resolveHostTenantId(ServerWebExchange exchange) {
        String host = exchange.getRequest().getHeaders().getHost() == null
                ? exchange.getRequest().getURI().getHost()
                : exchange.getRequest().getHeaders().getHost().getHostString();
        return tenantProperties.resolve(host);
    }

    private ServerWebExchange addTenantHeader(ServerWebExchange exchange, Long tenantId) {
        if (tenantId == null) {
            return exchange;
        }
        ServerHttpRequest request = exchange.getRequest().mutate()
                .headers(headers -> headers.set(RequestHeaderKeys.TENANT_ID.getValue(), String.valueOf(tenantId)))
                .build();
        return exchange.mutate().request(request).build();
    }

    private ServerWebExchange addUserHeaders(ServerWebExchange exchange, UserTokenClaims tokenClaims, Long tenantId) {
        ServerHttpRequest request = exchange.getRequest().mutate()
                .headers(h -> {
                    h.set(RequestHeaderKeys.USER_ID.getValue(), String.valueOf(tokenClaims.userId()));
                    h.set(RequestHeaderKeys.USER_NAME.getValue(), tokenClaims.userName());
                    h.set(RequestHeaderKeys.USER_ROLE.getValue(), tokenClaims.userRole());
                    if (tenantId == null) {
                        h.remove(RequestHeaderKeys.TENANT_ID.getValue());
                    } else {
                        h.set(RequestHeaderKeys.TENANT_ID.getValue(), String.valueOf(tenantId));
                    }
                })
                .build();
        return exchange.mutate().request(request).build();
    }

    private Mono<Void> writeForbidden(ServerWebExchange exchange, String errorCode) {
        ServerHttpResponse response = exchange.getResponse();
        response.setStatusCode(HttpStatus.FORBIDDEN);
        response.getHeaders().setContentType(MediaType.APPLICATION_JSON);
        String payload = toJson(Map.of(
                "code", errorCode,
                "message", "Tenant context does not match the requested domain",
                "path", exchange.getRequest().getPath().value(),
                "timestamp", Instant.now().toString()));
        DataBuffer buffer = response.bufferFactory().wrap(payload.getBytes(StandardCharsets.UTF_8));
        return response.writeWith(Mono.just(buffer));
    }

    private Mono<Void> writeUnauthorized(ServerWebExchange exchange, String errorCode) {
        ServerHttpResponse response = exchange.getResponse();
        response.setStatusCode(HttpStatus.UNAUTHORIZED);
        response.getHeaders().setContentType(MediaType.APPLICATION_JSON);
        String payload = toJson(Map.of(
                "code", errorCode,
                "message", "Authentication failed",
                "path", exchange.getRequest().getPath().value(),
                "timestamp", Instant.now().toString()));
        DataBuffer buffer = response.bufferFactory().wrap(payload.getBytes(StandardCharsets.UTF_8));
        return response.writeWith(Mono.just(buffer));
    }

    private String toJson(Map<String, String> payload) {
        try {
            return objectMapper.writeValueAsString(payload);
        } catch (JsonProcessingException exception) {
            return "{\"code\":\"AUTH_RESPONSE_SERIALIZATION_ERROR\",\"message\":\"Authentication failed\"}";
        }
    }

    @Override
    public int getOrder() {
        return -100;
    }
}