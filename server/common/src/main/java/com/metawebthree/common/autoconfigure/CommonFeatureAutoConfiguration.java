package com.metawebthree.common.autoconfigure;

import org.springframework.boot.actuate.autoconfigure.health.HealthEndpointAutoConfiguration;
import org.springframework.boot.actuate.autoconfigure.metrics.MetricsAutoConfiguration;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.context.annotation.Import;

@AutoConfiguration(after = {
        HealthEndpointAutoConfiguration.class,
        MetricsAutoConfiguration.class,
        AuditMapperScanAutoConfiguration.class
})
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
