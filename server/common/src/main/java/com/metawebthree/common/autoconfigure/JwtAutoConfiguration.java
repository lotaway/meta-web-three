package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.utils.UserJwtUtil;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Bean;

@AutoConfiguration
@ConditionalOnWebApplication
@ConditionalOnClass(name = "io.jsonwebtoken.Claims")
@ConditionalOnProperty(prefix = "meta.common.features.jwt", name = "enabled", havingValue = "true")
public class JwtAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean(UserJwtUtil.class)
    UserJwtUtil userJwtUtil() {
        return new UserJwtUtil();
    }
}
