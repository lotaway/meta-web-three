package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.aitest.AiTestController;
import com.metawebthree.common.utils.RocksDBManager;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class CommonOptionalComponentOverrideTest {

    @Test
    void customAiTestControllerOverridesTheScannedDefault() {
        AiTestController custom = mock(AiTestController.class);
        new WebApplicationContextRunner()
                .withUserConfiguration(AiTestController.class)
                .withBean(AiTestController.class, () -> custom)
                .withPropertyValues("meta.common.features.ai-test.enabled=true")
                .run(context -> {
                    assertThat(context.getBeansOfType(AiTestController.class)).hasSize(1);
                    assertThat(context.getBean(AiTestController.class)).isSameAs(custom);
                });
    }

    @Test
    void customRocksDbManagerOverridesTheScannedDefault() {
        RocksDBManager custom = mock(RocksDBManager.class);
        new WebApplicationContextRunner()
                .withUserConfiguration(RocksDBManager.class)
                .withBean(RocksDBManager.class, () -> custom)
                .withPropertyValues("meta.common.features.rocksdb-manager.enabled=true")
                .run(context -> {
                    assertThat(context.getBeansOfType(RocksDBManager.class)).hasSize(1);
                    assertThat(context.getBean(RocksDBManager.class)).isSameAs(custom);
                });
    }
}
