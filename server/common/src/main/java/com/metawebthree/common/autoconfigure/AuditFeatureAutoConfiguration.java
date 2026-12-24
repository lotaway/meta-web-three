package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Bean;

import com.metawebthree.common.audit.OperationLogAspect;
import com.metawebthree.common.audit.OperationLogController;
import com.metawebthree.common.audit.OperationLogRepository;
import com.metawebthree.common.audit.OperationLogService;

@AutoConfiguration(after = AuditMapperScanAutoConfiguration.class)
@ConditionalOnClass(name = "com.baomidou.mybatisplus.core.mapper.BaseMapper")
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@ConditionalOnProperty(prefix = "meta.common.storage.database", name = "enabled", havingValue = "true")
@ConditionalOnProperty(prefix = "meta.common.features.audit", name = "enabled", havingValue = "true")
@ConditionalOnBean(OperationLogRepository.class)
public class AuditFeatureAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean
    OperationLogService operationLogService() {
        return new OperationLogService();
    }

    @Bean
    @ConditionalOnMissingBean
    OperationLogAspect operationLogAspect() {
        return new OperationLogAspect();
    }

    @Bean
    @ConditionalOnMissingBean
    OperationLogController operationLogController() {
        return new OperationLogController();
    }
}
