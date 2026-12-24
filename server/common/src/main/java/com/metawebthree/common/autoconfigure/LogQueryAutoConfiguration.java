package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.log.LogQueryController;
import com.metawebthree.common.log.LogQueryService;

@AutoConfiguration
@ConditionalOnClass(name = "org.rocksdb.RocksDB")
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@ConditionalOnProperty(prefix = "meta.common.features.log-storage", name = "enabled", havingValue = "true")
@ConditionalOnProperty(prefix = "meta.common.features.log-query", name = "enabled", havingValue = "true")
public class LogQueryAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean
    LogQueryService logQueryService() {
        return new LogQueryService();
    }

    @Bean
    @ConditionalOnMissingBean
    LogQueryController logQueryController() {
        return new LogQueryController();
    }
}
