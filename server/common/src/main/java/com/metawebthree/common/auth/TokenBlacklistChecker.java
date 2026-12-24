package com.metawebthree.common.auth;

public interface TokenBlacklistChecker {

    boolean isBlacklisted(String token);
}
