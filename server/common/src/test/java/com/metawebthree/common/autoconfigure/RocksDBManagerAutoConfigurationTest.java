package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.utils.RocksDBManager;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.boot.test.context.FilteredClassLoader;

import java.nio.file.Path;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class RocksDBManagerAutoConfigurationTest {

    @TempDir
    Path tempDir;

    private final ApplicationContextRunner runner = new ApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(RocksDBManagerAutoConfiguration.class));

    @Test
    void rocksDbManagerIsDisabledByDefault() {
        runner.run(context -> assertThat(context).doesNotHaveBean(RocksDBManager.class));
    }

    @Test
    void rocksDbManagerIsSkippedWhenOptionalRuntimeIsMissing() {
        runner.withClassLoader(new FilteredClassLoader("org.rocksdb"))
                .withPropertyValues("meta.common.features.rocksdb-manager.enabled=true")
                .run(context -> assertThat(context).doesNotHaveBean("rocksDBManager"));
    }

    @Test
    void rocksDbManagerCanBeEnabledExplicitly() {
        runner.withPropertyValues(
                        "meta.common.features.rocksdb-manager.enabled=true",
                        "logging.data-path=" + tempDir.resolve("rocksdb"),
                        "logging.expire-time=86400000")
                .run(context -> {
                    RocksDBManager manager = context.getBean(RocksDBManager.class);
                    assertThat(manager).isNotNull();
                    manager.close();
                });
    }

    @Test
    void customRocksDbManagerOverridesTheDefault() {
        RocksDBManager custom = mock(RocksDBManager.class);
        runner.withPropertyValues(
                        "meta.common.features.rocksdb-manager.enabled=true",
                        "logging.expire-time=86400000")
                .withBean("customRocksDBManager", RocksDBManager.class, () -> custom)
                .run(context -> assertThat(context.getBean(RocksDBManager.class)).isSameAs(custom));
    }
}
