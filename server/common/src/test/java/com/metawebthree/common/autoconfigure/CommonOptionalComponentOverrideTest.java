package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.aitest.AiTestController;
import com.metawebthree.common.trace.DistributedTraceService;
import com.metawebthree.common.utils.RocksDBManager;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class CommonOptionalComponentOverrideTest {

    @Test
    void customAiTestControllerOverridesTheDefault() {
        AiTestController custom = mock(AiTestController.class);
        new WebApplicationContextRunner()
                .withConfiguration(AutoConfigurations.of(CommonFeatureAutoConfiguration.class, AiTestAutoConfiguration.class))
                .withBean(DistributedTraceService.class, () -> mock(DistributedTraceService.class))
                .withBean(AiTestController.class, () -> custom)
                .withPropertyValues("meta.common.features.ai-test.enabled=true")
                .run(context -> {
                    assertThat(context.getBeansOfType(AiTestController.class)).hasSize(1);
                    assertThat(context.getBean(AiTestController.class)).isSameAs(custom);
                });
    }

    @Test
    void customRocksDbManagerOverridesTheDefault() {
        RocksDBManager custom = mock(RocksDBManager.class);
        new WebApplicationContextRunner()
                .withConfiguration(AutoConfigurations.of(RocksDBManagerAutoConfiguration.class))
                .withBean(RocksDBManager.class, () -> custom)
                .withPropertyValues(
                        "meta.common.features.rocksdb-manager.enabled=true",
                        "logging.expire-time=86400000")
                .run(context -> {
                    assertThat(context.getBeansOfType(RocksDBManager.class)).hasSize(1);
                    assertThat(context.getBean(RocksDBManager.class)).isSameAs(custom);
                });
    }
}
