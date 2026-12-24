package com.metawebthree.common.autoconfigure;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.charset.StandardCharsets;

import static org.assertj.core.api.Assertions.assertThat;

class CommonAutoConfigurationImportsTest {

    @Test
    void optInFeaturesAreRegisteredAsSpringBootAutoConfigurations() throws IOException {
        try (var input = getClass().getResourceAsStream(
                "/META-INF/spring/org.springframework.boot.autoconfigure.AutoConfiguration.imports")) {
            assertThat(input).isNotNull();
            var imports = new String(input.readAllBytes(), StandardCharsets.UTF_8).lines().toList();

            assertThat(imports).contains(
                    JwtAutoConfiguration.class.getName(),
                    MybatisPlusDefaultsAutoConfiguration.class.getName(),
                    MybatisPlusPaginationAutoConfiguration.class.getName(),
                    AuditMapperScanAutoConfiguration.class.getName(),
                    LegacyAuditMapperScanAutoConfiguration.class.getName(),
                    LegacyAuditFeatureAutoConfiguration.class.getName(),
                    AiTestAutoConfiguration.class.getName(),
                    RocksDBManagerAutoConfiguration.class.getName());
        }
    }
}
