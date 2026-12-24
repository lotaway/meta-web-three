package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.security.EncryptionAspect;
import com.metawebthree.common.security.EncryptionService;

@AutoConfiguration
@ConditionalOnProperty(prefix = "meta.common.features.encryption", name = "enabled", havingValue = "true")
public class EncryptionFeatureAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean
    EncryptionService encryptionService() {
        return new EncryptionService();
    }

    @Bean
    @ConditionalOnMissingBean
    EncryptionAspect encryptionAspect(EncryptionService encryptionService) {
        return new EncryptionAspect(encryptionService);
    }
}
