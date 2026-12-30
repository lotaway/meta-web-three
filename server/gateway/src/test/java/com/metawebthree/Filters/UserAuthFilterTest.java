package com.metawebthree.Filters;

import java.util.Map;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.mockito.Mockito;
import org.springframework.cloud.gateway.filter.GatewayFilterChain;
import org.springframework.http.HttpStatus;
import org.springframework.http.server.reactive.ServerHttpRequest;
import org.springframework.mock.http.server.reactive.MockServerHttpRequest;
import org.springframework.mock.web.server.MockServerWebExchange;
import org.springframework.web.server.ServerWebExchange;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.common.constants.RequestHeaderKeys;
import com.metawebthree.common.utils.InternalTokenUtil;
import com.metawebthree.gateway.auth.GatewayAuthProperties;
import com.metawebthree.gateway.auth.GatewayTenantProperties;
import com.metawebthree.gateway.auth.UserTokenClaims;
import com.metawebthree.gateway.auth.UserTokenValidator;

import reactor.core.publisher.Mono;

public class UserAuthFilterTest {

    @Test
    public void shouldSkipAuthenticationWhenPathIsExcluded() {
        UserTokenValidator tokenValidator = Mockito.mock(UserTokenValidator.class);
        InternalTokenUtil internalTokenUtil = Mockito.mock(InternalTokenUtil.class);
        Mockito.when(internalTokenUtil.generate()).thenReturn("test-internal-token");
        GatewayAuthProperties authProperties = defaultProperties();
        ObjectMapper objectMapper = new ObjectMapper();
        
        UserAuthFilter filter = new UserAuthFilter(tokenValidator, authProperties, new GatewayTenantProperties(Map.of()), objectMapper, internalTokenUtil);
        
        GatewayFilterChain chain = Mockito.mock(GatewayFilterChain.class);
        Mockito.when(chain.filter(Mockito.any(ServerWebExchange.class))).thenReturn(Mono.empty());
        
        ServerWebExchange exchange = MockServerWebExchange.from(
            MockServerHttpRequest.get("/mall-user-service/user/signIn").build());

        Mono<Void> result = filter.filter(exchange, chain);
        
        Assertions.assertNotNull(result);
        result.block();
        
        Mockito.verify(chain).filter(Mockito.any(ServerWebExchange.class));
        Mockito.verifyNoInteractions(tokenValidator);
    }

    @Test
    public void shouldReturnUnauthorizedWhenAuthorizationHeaderMissing() {
        UserTokenValidator tokenValidator = Mockito.mock(UserTokenValidator.class);
        InternalTokenUtil internalTokenUtil = Mockito.mock(InternalTokenUtil.class);
        Mockito.when(internalTokenUtil.generate()).thenReturn("test-internal-token");
        GatewayAuthProperties authProperties = defaultProperties();
        ObjectMapper objectMapper = new ObjectMapper();
        
        UserAuthFilter filter = new UserAuthFilter(tokenValidator, authProperties, new GatewayTenantProperties(Map.of()), objectMapper, internalTokenUtil);
        
        ServerWebExchange exchange = MockServerWebExchange.from(
            MockServerHttpRequest.get("/mall-user-service/user/profile").build());

        filter.filter(exchange, Mockito.mock(GatewayFilterChain.class)).block();

        Assertions.assertEquals(HttpStatus.UNAUTHORIZED, exchange.getResponse().getStatusCode());
        String body = ((MockServerWebExchange) exchange).getResponse().getBodyAsString().block();
        Assertions.assertTrue(body.contains("AUTH_HEADER_INVALID"));
    }

    @Test
    public void shouldInjectUserHeadersWhenTokenIsValid() {
        UserTokenValidator tokenValidator = Mockito.mock(UserTokenValidator.class);
        InternalTokenUtil internalTokenUtil = Mockito.mock(InternalTokenUtil.class);
        Mockito.when(internalTokenUtil.generate()).thenReturn("test-internal-token");
        GatewayAuthProperties authProperties = defaultProperties();
        ObjectMapper objectMapper = new ObjectMapper();
        
        UserAuthFilter filter = new UserAuthFilter(tokenValidator, authProperties, new GatewayTenantProperties(Map.of()), objectMapper, internalTokenUtil);
        
        GatewayFilterChain chain = Mockito.mock(GatewayFilterChain.class);
        ArgumentCaptor<ServerWebExchange> exchangeCaptor = ArgumentCaptor.forClass(ServerWebExchange.class);
        Mockito.when(chain.filter(exchangeCaptor.capture())).thenReturn(Mono.empty());
        Mockito.when(tokenValidator.validate("valid-token"))
                .thenReturn(new UserTokenClaims(7L, "alice", "USER", 1L));
        ServerWebExchange exchange = MockServerWebExchange.from(
                MockServerHttpRequest.get("/mall-user-service/user/profile")
                        .header("Authorization", "Bearer valid-token")
                        .build());

        filter.filter(exchange, chain).block();

        ServerHttpRequest forwardedRequest = exchangeCaptor.getValue().getRequest();
        Assertions.assertEquals("7", forwardedRequest.getHeaders().getFirst(RequestHeaderKeys.USER_ID.getValue()));
        Assertions.assertEquals("alice", forwardedRequest.getHeaders().getFirst(RequestHeaderKeys.USER_NAME.getValue()));
        Assertions.assertEquals("USER", forwardedRequest.getHeaders().getFirst(RequestHeaderKeys.USER_ROLE.getValue()));
    }


    @Test
    public void shouldInjectTenantForTrustedAnonymousDomain() {
        UserTokenValidator tokenValidator = Mockito.mock(UserTokenValidator.class);
        InternalTokenUtil internalTokenUtil = Mockito.mock(InternalTokenUtil.class);
        Mockito.when(internalTokenUtil.generate()).thenReturn("test-internal-token");
        GatewayFilterChain chain = Mockito.mock(GatewayFilterChain.class);
        ArgumentCaptor<ServerWebExchange> captor = ArgumentCaptor.forClass(ServerWebExchange.class);
        Mockito.when(chain.filter(captor.capture())).thenReturn(Mono.empty());
        GatewayTenantProperties tenantProperties = new GatewayTenantProperties(
                java.util.Map.of("shop.example.com", 9L));
        UserAuthFilter filter = new UserAuthFilter(tokenValidator, defaultProperties(), tenantProperties,
                new ObjectMapper(), internalTokenUtil);
        ServerWebExchange exchange = MockServerWebExchange.from(
                MockServerHttpRequest.get("https://shop.example.com/mall-user-service/user/signIn")
                        .header("Host", "shop.example.com").build());

        filter.filter(exchange, chain).block();

        Assertions.assertEquals("9", captor.getValue().getRequest().getHeaders()
                .getFirst(RequestHeaderKeys.TENANT_ID.getValue()));
        Mockito.verifyNoInteractions(tokenValidator);
    }

    @Test
    public void shouldRejectAuthenticatedTenantThatConflictsWithTrustedDomain() {
        UserTokenValidator tokenValidator = Mockito.mock(UserTokenValidator.class);
        InternalTokenUtil internalTokenUtil = Mockito.mock(InternalTokenUtil.class);
        Mockito.when(tokenValidator.validate("valid-token"))
                .thenReturn(new UserTokenClaims(7L, "alice", "USER", 2L));
        UserAuthFilter filter = new UserAuthFilter(tokenValidator, defaultProperties(),
                new GatewayTenantProperties(java.util.Map.of("shop.example.com", 9L)),
                new ObjectMapper(), internalTokenUtil);
        ServerWebExchange exchange = MockServerWebExchange.from(
                MockServerHttpRequest.get("https://shop.example.com/mall-user-service/user/profile")
                        .header("Host", "shop.example.com")
                        .header("Authorization", "Bearer valid-token").build());

        filter.filter(exchange, Mockito.mock(GatewayFilterChain.class)).block();

        Assertions.assertEquals(HttpStatus.FORBIDDEN, exchange.getResponse().getStatusCode());
    }

    @Test
    public void shouldUseTrustedDomainWhenAuthenticatedTokenHasNoTenantClaim() {
        UserTokenValidator tokenValidator = Mockito.mock(UserTokenValidator.class);
        InternalTokenUtil internalTokenUtil = Mockito.mock(InternalTokenUtil.class);
        Mockito.when(internalTokenUtil.generate()).thenReturn("test-internal-token");
        Mockito.when(tokenValidator.validate("valid-token"))
                .thenReturn(new UserTokenClaims(7L, "alice", "USER", null));
        GatewayFilterChain chain = Mockito.mock(GatewayFilterChain.class);
        ArgumentCaptor<ServerWebExchange> captor = ArgumentCaptor.forClass(ServerWebExchange.class);
        Mockito.when(chain.filter(captor.capture())).thenReturn(Mono.empty());
        UserAuthFilter filter = new UserAuthFilter(tokenValidator, defaultProperties(),
                new GatewayTenantProperties(Map.of("shop.example.com", 9L)),
                new ObjectMapper(), internalTokenUtil);
        ServerWebExchange exchange = MockServerWebExchange.from(
                MockServerHttpRequest.get("https://shop.example.com/mall-user-service/user/profile")
                        .header("Authorization", "Bearer valid-token").build());

        filter.filter(exchange, chain).block();

        Assertions.assertEquals("9", captor.getValue().getRequest().getHeaders()
                .getFirst(RequestHeaderKeys.TENANT_ID.getValue()));
    }

    @Test
    public void shouldStripSpoofedTenantHeaderWhenDomainIsUnmapped() {
        UserTokenValidator tokenValidator = Mockito.mock(UserTokenValidator.class);
        InternalTokenUtil internalTokenUtil = Mockito.mock(InternalTokenUtil.class);
        Mockito.when(internalTokenUtil.generate()).thenReturn("test-internal-token");
        GatewayFilterChain chain = Mockito.mock(GatewayFilterChain.class);
        ArgumentCaptor<ServerWebExchange> captor = ArgumentCaptor.forClass(ServerWebExchange.class);
        Mockito.when(chain.filter(captor.capture())).thenReturn(Mono.empty());
        UserAuthFilter filter = new UserAuthFilter(tokenValidator, defaultProperties(),
                new GatewayTenantProperties(Map.of()), new ObjectMapper(), internalTokenUtil);
        ServerWebExchange exchange = MockServerWebExchange.from(
                MockServerHttpRequest.get("/mall-user-service/user/signIn")
                        .header(RequestHeaderKeys.TENANT_ID.getValue(), "999").build());

        filter.filter(exchange, chain).block();

        Assertions.assertNull(captor.getValue().getRequest().getHeaders()
                .getFirst(RequestHeaderKeys.TENANT_ID.getValue()));
    }

    private GatewayAuthProperties defaultProperties() {
        return new GatewayAuthProperties(
                "Authorization",
                "Bearer ",
                "/",
                java.util.List.of(
                        "/mall-user-service/user/signIn",
                        "/mall-user-service/user/create",
                        "/mall-user-service/user/checkWeb3SignerMessage",
                        "/mall-user-service/admin/login",
                        "/actuator"),
                java.util.List.of("/v3/api-docs", "/swagger-ui"),
                java.util.List.of(),  // rbacExcludedPathPatterns
                java.util.Map.of(),
                java.util.Map.of());
    }
}