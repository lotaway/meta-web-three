package com.metawebthree.common.utils;

import io.jsonwebtoken.Claims;
import io.jsonwebtoken.ExpiredJwtException;
import io.jsonwebtoken.JwtParser;
import io.jsonwebtoken.JwtParserBuilder;
import io.jsonwebtoken.Jwts;
import io.jsonwebtoken.MalformedJwtException;
import io.jsonwebtoken.SignatureAlgorithm;
import io.jsonwebtoken.UnsupportedJwtException;
import jakarta.annotation.PostConstruct;

import org.springframework.beans.factory.annotation.Value;

import java.security.Key;
import java.nio.charset.StandardCharsets;
import java.security.SignatureException;
import java.util.Date;
import java.util.Map;
import java.util.Optional;

import javax.crypto.spec.SecretKeySpec;

public class JwtUtil {

    // HS512 requires a key of at least 512 bits (64 bytes); the configured value must
    // be long enough or signing/verification fails with jjwt's WeakKeyException.
    @Value("${jwt.secret}")
    protected String secret;

    @PostConstruct
    public void validateSecret() {
        if (secret.getBytes(StandardCharsets.UTF_8).length < 64) {
            throw new IllegalStateException("jwt.secret must contain at least 64 UTF-8 bytes for HS512");
        }
    }

    @Value("${name:JWT}")
    protected String name;

    protected String value = "JWT";

    public String generate(String subject) {
        return Jwts.builder()
                .setHeaderParam(name, value)
                .setSubject(subject)
                .setIssuedAt(new Date())
                .signWith(getSignKey())
                .compact();
    }

    public String generate(String subject, Map<String, Object> claimsMap) {
        return generate(subject, claimsMap, getDefaultExpiration());
    }

    public String generate(String subject, Map<String, Object> claimsMap, Date expiration) {
        return Jwts.builder()
                .setHeaderParam(name, value)
                // setClaims replaces the whole claim set, so it must run before
                // setSubject/setIssuedAt/setExpiration or the subject would be dropped.
                .setClaims(claimsMap)
                .setSubject(subject)
                .setIssuedAt(new Date())
                .setExpiration(expiration)
                .signWith(getSignKey())
                .compact();
    }

    public Date getDefaultExpiration() {
        return DateEnum.ONE_MONTH.toAfterThisAsDate();
    }

    protected Key getSignKey() {
        return new SecretKeySpec(secret.getBytes(StandardCharsets.UTF_8), SignatureAlgorithm.HS512.getJcaName());
    }

    public Claims decode(String token) throws ExpiredJwtException, UnsupportedJwtException, MalformedJwtException,
            SignatureException, IllegalArgumentException {
        JwtParserBuilder builder = Jwts.parserBuilder();
        builder.setSigningKey(getSignKey());
        JwtParser parser = builder.build();
        return parser.parseClaimsJws(token).getBody();
    }

    public Optional<Claims> tryDecode(String token) {
        try {
            return Optional.of(decode(token));
        } catch (Throwable e) {
            return Optional.empty();
        }
    }

    public boolean isTokenExpired(Date expiration) {
        return expiration.before(new Date());
    }

    public boolean isTokenNotExpired(Date expiration) {
        return !isTokenExpired(expiration);
    }

}
