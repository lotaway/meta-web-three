package com.metawebthree.common.autoconfigure;

import org.springframework.boot.actuate.health.HealthEndpoint;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.alert.AlertAspect;
import com.metawebthree.common.alert.AlertController;
import com.metawebthree.common.alert.AlertService;

@AutoConfiguration
@ConditionalOnClass(name = "org.apache.dubbo.config.annotation.DubboService")
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@ConditionalOnClass(HealthEndpoint.class)
@ConditionalOnBean(HealthEndpoint.class)
@ConditionalOnProperty(prefix = "meta.common.features.alert", name = "enabled", havingValue = "true")
public class AlertFeatureAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean
    AlertService alertService() {
        return new AlertService();
    }

    @Bean
    @ConditionalOnMissingBean
    AlertAspect alertAspect() {
        return new AlertAspect();
    }

    @Bean
    @ConditionalOnMissingBean
    AlertController alertController() {
        return new AlertController();
    }
}
