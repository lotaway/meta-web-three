package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.context.annotation.Import;

@AutoConfiguration
@Import({
        TraceFeatureAutoConfiguration.class,
        TenantFeatureAutoConfiguration.class,
        AuditFeatureAutoConfiguration.class,
        MetricsFeatureAutoConfiguration.class,
        AlertFeatureAutoConfiguration.class,
        EncryptionFeatureAutoConfiguration.class
})
public class CommonFeatureAutoConfiguration {
}
