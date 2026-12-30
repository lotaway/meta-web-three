package com.metawebthree.common.autoconfigure;

import com.baomidou.mybatisplus.core.config.GlobalConfig;
import com.metawebthree.common.audit.OperationLogAspect;
import com.metawebthree.common.audit.OperationLogController;
import com.metawebthree.common.audit.OperationLogRepository;
import com.metawebthree.common.audit.OperationLogService;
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

class AuditMapperScanAutoConfigurationTest {

    private final WebApplicationContextRunner runner = new WebApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(
                    DatabaseAutoConfiguration.class,
                    AuditMapperScanAutoConfiguration.class,
                    CommonFeatureAutoConfiguration.class))
            .withBean(SqlSessionFactory.class, () -> {
                SqlSessionFactory factory = mock(SqlSessionFactory.class);
                Configuration configuration = new Configuration();
                configuration.setEnvironment(new Environment("test", new JdbcTransactionFactory(), mock(DataSource.class)));
                when(factory.getConfiguration()).thenReturn(configuration);
                return factory;
            });

    @Test
    void auditCannotBeEnabledWithoutDatabaseOptIn() {
        runner.withPropertyValues("meta.common.features.audit.enabled=true")
                .run(context -> {
                    assertThat(context).doesNotHaveBean(OperationLogRepository.class);
                    assertThat(context).doesNotHaveBean(OperationLogService.class);
                });
    }

    @Test
    void customAuditRepositoryOverridesMapperScanDefault() {
        OperationLogRepository custom = mock(OperationLogRepository.class);
        runner.withPropertyValues(
                        "meta.common.storage.database.enabled=true",
                        "meta.common.features.audit.enabled=true")
                .withBean(OperationLogRepository.class, () -> custom)
                .run(context -> {
                    assertThat(context.getBean(OperationLogRepository.class)).isSameAs(custom);
                    assertThat(context).hasSingleBean(OperationLogService.class);
                });
    }

    @Test
    void auditMapperAndServicesAreCreatedOnlyWhenDatabaseAndAuditAreEnabled() {
        runner.run(context -> {
            assertThat(context).doesNotHaveBean(GlobalConfig.class);
            assertThat(context).doesNotHaveBean(OperationLogRepository.class);
            assertThat(context).doesNotHaveBean(OperationLogService.class);
            assertThat(context).doesNotHaveBean(OperationLogAspect.class);
            assertThat(context).doesNotHaveBean(OperationLogController.class);
        });

        runner.withPropertyValues(
                        "meta.common.storage.database.enabled=true",
                        "meta.common.features.audit.enabled=true")
                .run(context -> {
                    assertThat(context).hasSingleBean(GlobalConfig.class);
                    assertThat(context).hasSingleBean(OperationLogRepository.class);
                    assertThat(context).hasSingleBean(OperationLogService.class);
                    assertThat(context).hasSingleBean(OperationLogAspect.class);
                    assertThat(context).hasSingleBean(OperationLogController.class);
                });
    }
}
