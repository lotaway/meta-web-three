package com.metawebthree.common.autoconfigure;

import org.springframework.beans.factory.ObjectProvider;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.annotations.PermissionChecker;
import com.metawebthree.common.annotations.RequirePermissionAspect;
import com.metawebthree.common.auth.TokenBlacklistChecker;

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
