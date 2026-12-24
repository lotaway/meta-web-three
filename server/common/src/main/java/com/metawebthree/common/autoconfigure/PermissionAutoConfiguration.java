package com.metawebthree.common.autoconfigure;

import org.springframework.beans.factory.ObjectProvider;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.annotations.PermissionChecker;
import com.metawebthree.common.annotations.RequirePermissionAspect;
import com.metawebthree.common.auth.TokenBlacklistChecker;

/**
 * Activates {@code @RequirePermission} in every servlet service. If a service
 * does not provide a {@link PermissionChecker}, annotated requests fail closed
 * with HTTP 403 instead of silently bypassing authorization.
 */
@AutoConfiguration
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
public class PermissionAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean
    public RequirePermissionAspect requirePermissionAspect(
            ObjectProvider<PermissionChecker> permissionCheckers,
            ObjectProvider<TokenBlacklistChecker> tokenBlacklistService) {
        return new RequirePermissionAspect(permissionCheckers, tokenBlacklistService);
    }
}
