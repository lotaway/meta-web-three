package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.VO.PageConfigVO;
import com.metawebthree.common.utils.UserJwtUtil;

@AutoConfiguration
@ConditionalOnWebApplication
public class CommonSecurityBeansAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean(UserJwtUtil.class)
    @ConditionalOnProperty(prefix = "meta.common.features.jwt", name = "enabled", havingValue = "true")
    UserJwtUtil userJwtUtil() {
        return new UserJwtUtil();
    }

    @Bean
    @ConditionalOnMissingBean(PageConfigVO.class)
    @ConditionalOnProperty(prefix = "meta.common.features.page-config", name = "enabled", havingValue = "true")
    PageConfigVO pageConfigVO() {
        return new PageConfigVO();
    }
}
