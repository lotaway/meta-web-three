package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.filter.TenantContextFilter;

@AutoConfiguration
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@ConditionalOnProperty(prefix = "meta.common.features.tenant", name = "enabled", havingValue = "true")
public class TenantFeatureAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean
    TenantContextFilter tenantContextFilter() {
        return new TenantContextFilter();
    }
}
