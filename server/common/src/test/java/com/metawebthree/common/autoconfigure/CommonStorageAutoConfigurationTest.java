package com.metawebthree.common.autoconfigure;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.kafka.core.KafkaTemplate;

import com.baomidou.mybatisplus.core.config.GlobalConfig;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.common.cloud.StorageService;
import com.metawebthree.common.event.DomainEventPublisher;
import com.metawebthree.common.services.DistributedCacheService;
import com.metawebthree.common.utils.RocketMQ.MQConsumer;
import com.metawebthree.common.utils.RocketMQ.MQProducer;

import co.elastic.clients.elasticsearch.ElasticsearchClient;
import io.minio.MinioClient;
import software.amazon.awssdk.services.s3.S3Client;

class CommonStorageAutoConfigurationTest {

    private final ApplicationContextRunner runner = new ApplicationContextRunner();

    @Test
    void databaseIsDisabledByDefault() {
        runner.withConfiguration(AutoConfigurations.of(DatabaseAutoConfiguration.class))
                .run(context -> assertThat(context).doesNotHaveBean(GlobalConfig.class));
    }

    @Test
    void databaseIsEnabledExplicitly() {
        runner.withPropertyValues("meta.common.storage.database.enabled=true")
                .withConfiguration(AutoConfigurations.of(DatabaseAutoConfiguration.class))
                .run(context -> assertThat(context).hasSingleBean(GlobalConfig.class));
    }

    @Test
    void databaseDefaultsCanBeOverridden() {
        GlobalConfig custom = new GlobalConfig();
        runner.withPropertyValues("meta.common.storage.database.enabled=true")
                .withBean(GlobalConfig.class, () -> custom)
                .withConfiguration(AutoConfigurations.of(DatabaseAutoConfiguration.class))
                .run(context -> assertThat(context.getBean(GlobalConfig.class)).isSameAs(custom));
    }

    @Test
    void externalStorageCapabilitiesAreDisabledByDefault() {
        runner.withConfiguration(AutoConfigurations.of(
                RedisCacheAutoConfiguration.class,
                ElasticsearchAutoConfiguration.class,
                RocketMQAutoConfiguration.class,
                ObjectStorageAutoConfiguration.class))
                .run(context -> {
                    assertThat(context).doesNotHaveBean(DistributedCacheService.class);
                    assertThat(context).doesNotHaveBean(ElasticsearchClient.class);
                    assertThat(context).doesNotHaveBean(MQProducer.class);
                    assertThat(context).doesNotHaveBean(MQConsumer.class);
                    assertThat(context).doesNotHaveBean(StorageService.class);
                });
    }

    @Test
    void localObjectStorageDoesNotCreateRemoteClients() {
        runner.withPropertyValues(
                "meta.common.storage.object.enabled=true",
                "storage.type=local")
                .withConfiguration(AutoConfigurations.of(
                        ObjectStorageAutoConfiguration.class,
                        MinioStorageAutoConfiguration.class,
                        S3StorageAutoConfiguration.class))
                .run(context -> {
                    assertThat(context).hasSingleBean(StorageService.class);
                    assertThat(context.getBean(StorageService.class).getClass().getSimpleName())
                            .isEqualTo("LocalStorageService");
                    assertThat(context).doesNotHaveBean(MinioClient.class);
                    assertThat(context).doesNotHaveBean(S3Client.class);
                });
    }

    @Test
    void customObjectStorageBeanOverridesTheDefault() {
        StorageService custom = mock(StorageService.class);
        runner.withPropertyValues(
                "meta.common.storage.object.enabled=true",
                "storage.type=local")
                .withBean(StorageService.class, () -> custom)
                .withConfiguration(AutoConfigurations.of(ObjectStorageAutoConfiguration.class))
                .run(context -> {
                    assertThat(context.getBean(StorageService.class)).isSameAs(custom);
                    assertThat(context.getBeansOfType(StorageService.class)).hasSize(1);
                });
    }

    @Test
    void domainEventsRequireBothKafkaTemplateAndOptIn() {
        runner.withBean(KafkaTemplate.class, () -> mock(KafkaTemplate.class))
                .withBean(ObjectMapper.class, ObjectMapper::new)
                .withConfiguration(AutoConfigurations.of(DomainEventAutoConfiguration.class))
                .run(context -> assertThat(context).doesNotHaveBean(DomainEventPublisher.class));

        runner.withPropertyValues("meta.common.storage.kafka.enabled=true")
                .withBean(KafkaTemplate.class, () -> mock(KafkaTemplate.class))
                .withBean(ObjectMapper.class, ObjectMapper::new)
                .withConfiguration(AutoConfigurations.of(DomainEventAutoConfiguration.class))
                .run(context -> assertThat(context).hasSingleBean(DomainEventPublisher.class));
    }
}
