package com.metawebthree.common.autoconfigure;

import com.meta.common.audit.AuditAspect;
import com.meta.common.audit.AuditController;
import com.meta.common.audit.AuditLogRepository;
import com.meta.common.audit.AuditLogService;
import com.metawebthree.common.log.LogQueryController;
import com.metawebthree.common.log.LogQueryService;
import com.metawebthree.common.utils.RocksDBManager;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;
import org.springframework.boot.test.context.FilteredClassLoader;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

class LegacyCommonFeatureOptInTest {

    private final WebApplicationContextRunner auditRunner = new WebApplicationContextRunner()
            .withUserConfiguration(AuditLogService.class, AuditAspect.class, AuditController.class);

    private final WebApplicationContextRunner rocksDbRunner = new WebApplicationContextRunner()
            .withUserConfiguration(LogQueryService.class, LogQueryController.class, RocksDBManager.class);

    private final WebApplicationContextRunner logQueryAutoConfigurationRunner = new WebApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(LogQueryAutoConfiguration.class));

    @Test
    void legacyAuditComponentsAreDisabledByDefault() {
        auditRunner.run(context -> {
            assertThat(context).doesNotHaveBean(AuditLogService.class);
            assertThat(context).doesNotHaveBean(AuditAspect.class);
            assertThat(context).doesNotHaveBean(AuditController.class);
        });
    }

    @Test
    void legacyAuditComponentsCanBeEnabledTogether() {
        auditRunner.withPropertyValues("meta.common.features.legacy-audit.enabled=true")
                .withBean(AuditLogRepository.class, () -> mock(AuditLogRepository.class))
                .run(context -> {
                    assertThat(context).hasSingleBean(AuditLogService.class);
                    assertThat(context).hasSingleBean(AuditAspect.class);
                    assertThat(context).hasSingleBean(AuditController.class);
                });
    }

    @Test
    void newAuditFeatureDoesNotEnableLegacyAuditComponents() {
        auditRunner.withPropertyValues("meta.common.features.audit.enabled=true")
                .run(context -> {
                    assertThat(context).doesNotHaveBean(AuditLogService.class);
                    assertThat(context).doesNotHaveBean(AuditAspect.class);
                    assertThat(context).doesNotHaveBean(AuditController.class);
                });
    }

    @Test
    void rocksDbFeaturesAreDisabledByDefault() {
        rocksDbRunner.run(context -> {
            assertThat(context).doesNotHaveBean(LogQueryService.class);
            assertThat(context).doesNotHaveBean(LogQueryController.class);
            assertThat(context).doesNotHaveBean(RocksDBManager.class);
        });
    }

    @Test
    void logQueryAutoConfigurationIsDisabledByDefault() {
        logQueryAutoConfigurationRunner.run(context -> {
            assertThat(context).doesNotHaveBean(LogQueryService.class);
            assertThat(context).doesNotHaveBean(LogQueryController.class);
        });
    }

    @Test
    void logQueryAutoConfigurationRequiresBothFeatureSwitches() {
        logQueryAutoConfigurationRunner.withPropertyValues("meta.common.features.log-query.enabled=true")
                .run(context -> {
                    assertThat(context).doesNotHaveBean(LogQueryService.class);
                    assertThat(context).doesNotHaveBean(LogQueryController.class);
                });
    }

    @Test
    void logQueryAutoConfigurationIsSkippedWhenOptionalRuntimeIsMissing() {
        logQueryAutoConfigurationRunner.withClassLoader(new FilteredClassLoader("org.rocksdb"))
                .withPropertyValues(
                        "meta.common.features.log-storage.enabled=true",
                        "meta.common.features.log-query.enabled=true")
                .run(context -> {
                    assertThat(context).doesNotHaveBean("logQueryService");
                    assertThat(context).doesNotHaveBean("logQueryController");
                });
    }

    @Test
    void logQueryAutoConfigurationUsesCustomServiceWhenEnabled() {
        LogQueryService custom = mock(LogQueryService.class);
        logQueryAutoConfigurationRunner.withPropertyValues(
                        "meta.common.features.log-storage.enabled=true",
                        "meta.common.features.log-query.enabled=true")
                .withBean(LogQueryService.class, () -> custom)
                .run(context -> {
                    assertThat(context.getBean(LogQueryService.class)).isSameAs(custom);
                    assertThat(context).hasSingleBean(LogQueryController.class);
                });
    }

    @Test
    void logQueryRequiresLogStorageOptIn() {
        rocksDbRunner.withPropertyValues("meta.common.features.log-query.enabled=true")
                .run(context -> {
                    assertThat(context).doesNotHaveBean(LogQueryService.class);
                    assertThat(context).doesNotHaveBean(LogQueryController.class);
                });
    }
}
