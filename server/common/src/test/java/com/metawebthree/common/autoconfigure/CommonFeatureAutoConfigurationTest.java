package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.filter.TenantContextFilter;
import com.metawebthree.common.security.EncryptionAspect;
import com.metawebthree.common.security.EncryptionService;
import com.metawebthree.common.trace.DistributedTraceService;
import com.metawebthree.common.trace.RequestIdFilter;
import com.metawebthree.common.trace.TraceAspect;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;

import static org.assertj.core.api.Assertions.assertThat;

class CommonFeatureAutoConfigurationTest {

    private final WebApplicationContextRunner runner = new WebApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(CommonFeatureAutoConfiguration.class));

    @Test
    void registersServletFeaturesWithoutComponentScanning() {
        runner.run(context -> {
            assertThat(context).hasSingleBean(TenantContextFilter.class);
            assertThat(context).hasSingleBean(RequestIdFilter.class);
            assertThat(context).hasSingleBean(DistributedTraceService.class);
            assertThat(context).hasSingleBean(TraceAspect.class);
            assertThat(context).hasSingleBean(EncryptionService.class);
            assertThat(context).hasSingleBean(EncryptionAspect.class);
        });
    }
}
