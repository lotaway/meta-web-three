package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.VO.PageConfigVO;

@AutoConfiguration
@ConditionalOnWebApplication
public class CommonSecurityBeansAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean(PageConfigVO.class)
    @ConditionalOnProperty(prefix = "meta.common.features.page-config", name = "enabled", havingValue = "true")
    @ConfigurationProperties(prefix = "page-config")
    PageConfigVO pageConfigVO() {
        return new PageConfigVO();
    }
}
