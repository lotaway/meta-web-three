package com.metawebthree.common.autoconfigure;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.metawebthree.common.audit.OperationLogRepository;
import org.mybatis.spring.annotation.MapperScan;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;

@AutoConfiguration(after = DatabaseAutoConfiguration.class)
@ConditionalOnClass(BaseMapper.class)
@ConditionalOnProperty(prefix = "meta.common.storage.database", name = "enabled", havingValue = "true")
@ConditionalOnProperty(prefix = "meta.common.features.audit", name = "enabled", havingValue = "true")
@ConditionalOnMissingBean(OperationLogRepository.class)
@MapperScan(basePackages = "com.metawebthree.common.audit")
public class AuditMapperScanAutoConfiguration {
}
