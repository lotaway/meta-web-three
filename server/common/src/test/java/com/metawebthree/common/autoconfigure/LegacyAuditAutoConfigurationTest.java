package com.metawebthree.common.autoconfigure;

import com.meta.common.audit.AuditAspect;
import com.meta.common.audit.AuditController;
import com.meta.common.audit.AuditLogRepository;
import com.meta.common.audit.AuditLogService;
import org.apache.ibatis.mapping.Environment;
import org.apache.ibatis.session.Configuration;
import org.apache.ibatis.transaction.jdbc.JdbcTransactionFactory;
import org.apache.ibatis.session.SqlSessionFactory;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;

import javax.sql.DataSource;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

class LegacyAuditAutoConfigurationTest {

    private final WebApplicationContextRunner runner = new WebApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(
                    DatabaseAutoConfiguration.class,
                    LegacyAuditMapperScanAutoConfiguration.class,
                    LegacyAuditFeatureAutoConfiguration.class))
            .withBean(SqlSessionFactory.class, () -> {
                SqlSessionFactory factory = mock(SqlSessionFactory.class);
                Configuration configuration = new Configuration();
                configuration.setEnvironment(new Environment("test", new JdbcTransactionFactory(), mock(DataSource.class)));
                when(factory.getConfiguration()).thenReturn(configuration);
                return factory;
            });

    @Test
    void legacyAuditIsDisabledByDefaultAndSeparateFromNewAudit() {
        runner.run(context -> {
            assertThat(context).doesNotHaveBean(AuditLogRepository.class);
            assertThat(context).doesNotHaveBean(AuditLogService.class);
            assertThat(context).doesNotHaveBean(AuditAspect.class);
            assertThat(context).doesNotHaveBean(AuditController.class);
        });

        runner.withPropertyValues(
                        "meta.common.storage.database.enabled=true",
                        "meta.common.features.audit.enabled=true")
                .run(context -> {
                    assertThat(context).doesNotHaveBean(AuditLogRepository.class);
                    assertThat(context).doesNotHaveBean(AuditLogService.class);
                });
    }

    @Test
    void legacyAuditRequiresDatabaseAndItsOwnSwitch() {
        runner.withPropertyValues("meta.common.features.legacy-audit.enabled=true")
                .run(context -> {
                    assertThat(context).doesNotHaveBean(AuditLogRepository.class);
                    assertThat(context).doesNotHaveBean(AuditLogService.class);
                });

        runner.withPropertyValues(
                        "meta.common.storage.database.enabled=true",
                        "meta.common.features.legacy-audit.enabled=true")
                .run(context -> {
                    assertThat(context).hasSingleBean(AuditLogRepository.class);
                    assertThat(context).hasSingleBean(AuditLogService.class);
                    assertThat(context).hasSingleBean(AuditAspect.class);
                    assertThat(context).hasSingleBean(AuditController.class);
                });
    }

    @Test
    void customLegacyAuditRepositoryOverridesMapperScan() {
        AuditLogRepository custom = mock(AuditLogRepository.class);
        runner.withPropertyValues(
                        "meta.common.storage.database.enabled=true",
                        "meta.common.features.legacy-audit.enabled=true")
                .withBean(AuditLogRepository.class, () -> custom)
                .run(context -> {
                    assertThat(context.getBean(AuditLogRepository.class)).isSameAs(custom);
                    assertThat(context).hasSingleBean(AuditLogService.class);
                });
    }
}
