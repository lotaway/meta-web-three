package com.metawebthree.Filters;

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
        
        UserAuthFilter filter = new UserAuthFilter(tokenValidator, authProperties, objectMapper, internalTokenUtil);
        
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
        
        UserAuthFilter filter = new UserAuthFilter(tokenValidator, authProperties, objectMapper, internalTokenUtil);
        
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
        
        UserAuthFilter filter = new UserAuthFilter(tokenValidator, authProperties, objectMapper, internalTokenUtil);
        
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
    public void shouldAcceptWebSocketQueryTokenAndRemoveItFromForwardedUri() {
        UserTokenValidator tokenValidator = Mockito.mock(UserTokenValidator.class);
        InternalTokenUtil internalTokenUtil = Mockito.mock(InternalTokenUtil.class);
        Mockito.when(internalTokenUtil.generate()).thenReturn("signed-internal-token");
        Mockito.when(tokenValidator.validate("valid-token"))
                .thenReturn(new UserTokenClaims(7L, "alice", "ADMIN", 1L));
        UserAuthFilter filter = new UserAuthFilter(
                tokenValidator, defaultProperties(), new ObjectMapper(), internalTokenUtil);
        GatewayFilterChain chain = Mockito.mock(GatewayFilterChain.class);
        ArgumentCaptor<ServerWebExchange> exchangeCaptor = ArgumentCaptor.forClass(ServerWebExchange.class);
        Mockito.when(chain.filter(exchangeCaptor.capture())).thenReturn(Mono.empty());
        ServerWebExchange exchange = MockServerWebExchange.from(
                MockServerHttpRequest.get("/factory-service/ws/digital-twin?token=valid-token&device=7")
                        .header("Upgrade", "websocket")
                        .build());

        filter.filter(exchange, chain).block();

        ServerHttpRequest forwardedRequest = exchangeCaptor.getValue().getRequest();
        Assertions.assertNull(forwardedRequest.getQueryParams().getFirst("token"));
        Assertions.assertEquals("7", forwardedRequest.getQueryParams().getFirst("device"));
        Assertions.assertEquals("7", forwardedRequest.getHeaders().getFirst(RequestHeaderKeys.USER_ID.getValue()));
        Assertions.assertEquals("ADMIN", forwardedRequest.getHeaders().getFirst(RequestHeaderKeys.USER_ROLE.getValue()));
        Assertions.assertEquals("signed-internal-token", forwardedRequest.getHeaders().getFirst("X-Internal-Token"));
        Assertions.assertNull(forwardedRequest.getHeaders().getFirst("Authorization"));
    }

    @Test
    public void shouldNotAcceptWebSocketQueryTokenForRegularHttpRequests() {
        UserTokenValidator tokenValidator = Mockito.mock(UserTokenValidator.class);
        InternalTokenUtil internalTokenUtil = Mockito.mock(InternalTokenUtil.class);
        UserAuthFilter filter = new UserAuthFilter(
                tokenValidator, defaultProperties(), new ObjectMapper(), internalTokenUtil);
        ServerWebExchange exchange = MockServerWebExchange.from(
                MockServerHttpRequest.get("/factory-service/ws/digital-twin?token=valid-token").build());

        filter.filter(exchange, Mockito.mock(GatewayFilterChain.class)).block();

        Assertions.assertEquals(HttpStatus.UNAUTHORIZED, exchange.getResponse().getStatusCode());
        Mockito.verifyNoInteractions(tokenValidator);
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