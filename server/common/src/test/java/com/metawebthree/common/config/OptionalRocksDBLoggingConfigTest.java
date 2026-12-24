package com.metawebthree.common.config;

import org.junit.jupiter.api.Test;
import org.springframework.core.io.ClassPathResource;

import java.nio.charset.StandardCharsets;

import static org.assertj.core.api.Assertions.assertThat;

class OptionalRocksDBLoggingConfigTest {

    @Test
    void defaultLoggingConfigurationDoesNotLoadRocksDbAppender() throws Exception {
        String config = new ClassPathResource("logback-spring.xml")
                .getContentAsString(StandardCharsets.UTF_8);

        assertThat(config).doesNotContain("LogRocksDBAppender");
        assertThat(config).doesNotContain("ROCKSDB");
    }

    @Test
    void dedicatedRocksDbLoggingConfigurationCanBeSelectedExplicitly() throws Exception {
        String config = new ClassPathResource("logback-rocksdb-spring.xml")
                .getContentAsString(StandardCharsets.UTF_8);

        assertThat(config).contains("LogRocksDBAppender");
        assertThat(config).contains("meta.common.features.log-storage.enabled");
    }
}
