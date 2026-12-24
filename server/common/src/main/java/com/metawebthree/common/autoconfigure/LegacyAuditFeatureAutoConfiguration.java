package com.metawebthree.common.autoconfigure;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.meta.common.audit.AuditAspect;
import com.meta.common.audit.AuditController;
import com.meta.common.audit.AuditLogService;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.context.annotation.Import;

@AutoConfiguration(after = LegacyAuditMapperScanAutoConfiguration.class)
@ConditionalOnClass(BaseMapper.class)
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@ConditionalOnProperty(prefix = "meta.common.storage.database", name = "enabled", havingValue = "true")
@ConditionalOnProperty(prefix = "meta.common.features.legacy-audit", name = "enabled", havingValue = "true")
@Import({AuditLogService.class, AuditAspect.class, AuditController.class})
public class LegacyAuditFeatureAutoConfiguration {
}
