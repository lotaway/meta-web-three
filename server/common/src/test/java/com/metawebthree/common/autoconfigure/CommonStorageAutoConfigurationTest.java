package com.metawebthree.common.autoconfigure;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.autoconfigure.jdbc.DataSourceProperties;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Configuration;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.data.redis.connection.RedisConnectionFactory;
import org.springframework.data.redis.core.RedisTemplate;
import org.springframework.data.redis.core.StringRedisTemplate;
import javax.sql.DataSource;

import com.baomidou.mybatisplus.core.config.GlobalConfig;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.common.cloud.StorageService;
import com.metawebthree.common.event.DomainEventPublisher;
import com.metawebthree.common.elasticsearch.ElasticsearchOperations;
import com.metawebthree.common.services.QuartzManager;
import com.metawebthree.common.auth.TokenBlacklistService;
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
        @Configuration(proxyBeanMethods = false)
    @EnableConfigurationProperties(DataSourceProperties.class)
    static class DataSourcePropertiesConfiguration {
    }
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
    void serviceDatabaseCredentialsRemainConfigurable() {
        runner.withPropertyValues(
                        "spring.datasource.url=jdbc:postgresql://database.internal:5432/catalog",
                        "spring.datasource.username=catalog_service",
                        "spring.datasource.password=service_secret")
                .withUserConfiguration(DataSourcePropertiesConfiguration.class)
                .run(context -> {
                    DataSourceProperties properties = context.getBean(DataSourceProperties.class);
                    assertThat(properties.getUrl()).isEqualTo("jdbc:postgresql://database.internal:5432/catalog");
                    assertThat(properties.getUsername()).isEqualTo("catalog_service");
                    assertThat(properties.getPassword()).isEqualTo("service_secret");
                });
    }

    @Test
    void commonDatabaseDefaultsDoNotReplaceServiceDataSource() {
        DataSource custom = mock(DataSource.class);
        runner.withPropertyValues("meta.common.storage.database.enabled=true")
                .withBean(DataSource.class, () -> custom)
                .withConfiguration(AutoConfigurations.of(DatabaseAutoConfiguration.class))
                .run(context -> assertThat(context.getBean(DataSource.class)).isSameAs(custom));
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
    void redisHelpersAreCreatedOnlyWhenEnabledAndUseServiceBeans() {
        RedisConnectionFactory connectionFactory = mock(RedisConnectionFactory.class);
        RedisTemplate<String, Object> redisTemplate = mock(RedisTemplate.class);
        StringRedisTemplate stringRedisTemplate = mock(StringRedisTemplate.class);

        runner.withPropertyValues("meta.common.storage.redis.enabled=true")
                .withBean(RedisConnectionFactory.class, () -> connectionFactory)
                .withBean(RedisTemplate.class, () -> redisTemplate)
                .withBean(StringRedisTemplate.class, () -> stringRedisTemplate)
                .withConfiguration(AutoConfigurations.of(RedisCacheAutoConfiguration.class))
                .run(context -> {
                    assertThat(context).hasSingleBean(DistributedCacheService.class);
                    assertThat(context).hasSingleBean(TokenBlacklistService.class);
                    assertThat(context.getBean(DistributedCacheService.class)).isNotNull();
                    assertThat(context.getBean(TokenBlacklistService.class)).isNotNull();
                });
    }

    @Test
    void elasticsearchUsesTheServiceProvidedClient() {
        ElasticsearchClient client = mock(ElasticsearchClient.class);
        runner.withPropertyValues("meta.common.storage.elasticsearch.enabled=true")
                .withBean(ElasticsearchClient.class, () -> client)
                .withConfiguration(AutoConfigurations.of(ElasticsearchAutoConfiguration.class))
                .run(context -> {
                    assertThat(context).hasSingleBean(ElasticsearchOperations.class);
                    assertThat(context.getBean(ElasticsearchService.class).getClass()).isEqualTo(ElasticsearchService.class);
                });
    }

    @Test
    void rocketMqHelpersAreCreatedOnlyWhenEnabled() {
        runner.withPropertyValues(
                        "meta.common.storage.rocketmq.enabled=true",
                        "rocketmq.client.namesrv=127.0.0.1:9876")
                .withConfiguration(AutoConfigurations.of(RocketMQAutoConfiguration.class))
                .run(context -> {
                    assertThat(context).hasSingleBean(MQProducer.class);
                    assertThat(context).hasSingleBean(MQConsumer.class);
                });
    }

    @Test
    void quartzManagerIsCreatedOnlyWhenEnabled() {
        runner.withPropertyValues("meta.common.features.scheduler.enabled=true")
                .withConfiguration(AutoConfigurations.of(QuartzAutoConfiguration.class))
                .run(context -> assertThat(context).hasSingleBean(QuartzManager.class));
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
