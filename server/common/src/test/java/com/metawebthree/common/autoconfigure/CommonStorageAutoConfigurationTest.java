package com.metawebthree.common.autoconfigure;

import com.baomidou.mybatisplus.core.config.GlobalConfig;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.metawebthree.common.auth.TokenBlacklistChecker;
import com.metawebthree.common.auth.TokenBlacklistService;
import com.metawebthree.common.cloud.StorageService;
import com.metawebthree.common.elasticsearch.ElasticsearchOperations;
import com.metawebthree.common.elasticsearch.ElasticsearchService;
import com.metawebthree.common.event.DomainEventPublisher;
import com.metawebthree.common.services.DistributedCacheService;
import com.metawebthree.common.services.QuartzManager;
import com.metawebthree.common.utils.RocketMQ.MQConsumer;
import com.metawebthree.common.utils.RocketMQ.MQProducer;
import co.elastic.clients.elasticsearch.ElasticsearchClient;
import org.elasticsearch.client.RestClient;
import io.minio.MinioClient;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.cache.CacheManager;
import org.springframework.boot.autoconfigure.jdbc.DataSourceProperties;
import org.springframework.boot.autoconfigure.data.redis.RedisAutoConfiguration;
import org.springframework.boot.autoconfigure.data.redis.RedisProperties;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.context.annotation.Configuration;
import org.springframework.data.redis.connection.RedisConnectionFactory;
import org.springframework.data.redis.connection.lettuce.LettuceConnectionFactory;
import org.springframework.data.redis.core.RedisTemplate;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.kafka.core.KafkaTemplate;
import software.amazon.awssdk.services.s3.S3Client;

import javax.sql.DataSource;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;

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
                    assertThat(context).doesNotHaveBean(RedisConnectionFactory.class);
                    assertThat(context).doesNotHaveBean(RedisTemplate.class);
                    assertThat(context).doesNotHaveBean(DistributedCacheService.class);
                    assertThat(context).doesNotHaveBean(ElasticsearchClient.class);
                    assertThat(context).doesNotHaveBean(MQProducer.class);
                    assertThat(context).doesNotHaveBean(MQConsumer.class);
                    assertThat(context).doesNotHaveBean(StorageService.class);
                });
    }

    @Test
    void redisConnectionUsesSpringBootServiceProperties() {
        runner.withPropertyValues(
                        "meta.common.storage.redis.enabled=true",
                        "spring.data.redis.host=redis.internal",
                        "spring.data.redis.port=6380",
                        "spring.data.redis.database=4",
                        "spring.data.redis.username=service_user",
                        "spring.data.redis.password=service_secret")
                .withConfiguration(AutoConfigurations.of(
                        RedisCacheAutoConfiguration.class,
                        RedisAutoConfiguration.class))
                .run(context -> {
                    assertThat(context).hasSingleBean(RedisConnectionFactory.class);
                    LettuceConnectionFactory factory = context.getBean(LettuceConnectionFactory.class);
                    assertThat(factory.getHostName()).isEqualTo("redis.internal");
                    assertThat(factory.getPort()).isEqualTo(6380);
                    assertThat(factory.getDatabase()).isEqualTo(4);
                    RedisProperties properties = context.getBean(RedisProperties.class);
                    assertThat(properties.getUsername()).isEqualTo("service_user");
                    assertThat(properties.getPassword()).isEqualTo("service_secret");
                });
    }

    @Test
    void serviceCacheManagerOverridesCommonManagersWithoutAmbiguousCacheResolution() {
        RedisConnectionFactory connectionFactory = mock(RedisConnectionFactory.class);
        RedisTemplate<String, Object> redisTemplate = mock(RedisTemplate.class);
        StringRedisTemplate stringRedisTemplate = mock(StringRedisTemplate.class);
        CacheManager customCacheManager = mock(CacheManager.class);

        runner.withPropertyValues("meta.common.storage.redis.enabled=true")
                .withBean("cacheManager", CacheManager.class, () -> customCacheManager)
                .withBean(RedisConnectionFactory.class, () -> connectionFactory)
                .withBean(RedisTemplate.class, () -> redisTemplate)
                .withBean(StringRedisTemplate.class, () -> stringRedisTemplate)
                .withConfiguration(AutoConfigurations.of(RedisCacheAutoConfiguration.class, RedisAutoConfiguration.class))
                .run(context -> {
                    assertThat(context.getBean(CacheManager.class)).isSameAs(customCacheManager);
                    assertThat(context.getBeansOfType(CacheManager.class)).hasSize(1);
                    assertThat(context).doesNotHaveBean("redisCacheManager");
                    assertThat(context).doesNotHaveBean("caffeineCacheManager");
                    assertThat(context).hasSingleBean(DistributedCacheService.class);
                });
    }

    @Test
    void serviceTokenBlacklistCheckerOverridesCommonDefault() {
        RedisConnectionFactory connectionFactory = mock(RedisConnectionFactory.class);
        RedisTemplate<String, Object> redisTemplate = mock(RedisTemplate.class);
        StringRedisTemplate stringRedisTemplate = mock(StringRedisTemplate.class);
        TokenBlacklistChecker custom = mock(TokenBlacklistChecker.class);

        runner.withPropertyValues("meta.common.storage.redis.enabled=true")
                .withBean(TokenBlacklistChecker.class, () -> custom)
                .withBean(RedisConnectionFactory.class, () -> connectionFactory)
                .withBean(RedisTemplate.class, () -> redisTemplate)
                .withBean(StringRedisTemplate.class, () -> stringRedisTemplate)
                .withConfiguration(AutoConfigurations.of(RedisCacheAutoConfiguration.class, RedisAutoConfiguration.class))
                .run(context -> {
                    assertThat(context.getBean(TokenBlacklistChecker.class)).isSameAs(custom);
                    assertThat(context).doesNotHaveBean(TokenBlacklistService.class);
                });
    }

    @Test
    void serviceDistributedCacheServiceOverridesCommonDefault() {
        RedisConnectionFactory connectionFactory = mock(RedisConnectionFactory.class);
        RedisTemplate<String, Object> redisTemplate = mock(RedisTemplate.class);
        StringRedisTemplate stringRedisTemplate = mock(StringRedisTemplate.class);
        DistributedCacheService custom = mock(DistributedCacheService.class);

        runner.withPropertyValues("meta.common.storage.redis.enabled=true")
                .withBean(DistributedCacheService.class, () -> custom)
                .withBean(RedisConnectionFactory.class, () -> connectionFactory)
                .withBean(RedisTemplate.class, () -> redisTemplate)
                .withBean(StringRedisTemplate.class, () -> stringRedisTemplate)
                .withConfiguration(AutoConfigurations.of(RedisCacheAutoConfiguration.class, RedisAutoConfiguration.class))
                .run(context -> assertThat(context.getBean(DistributedCacheService.class)).isSameAs(custom));
    }

    @Test
    void serviceStringRedisTemplateDoesNotSuppressCommonGenericRedisTemplate() {
        RedisConnectionFactory connectionFactory = mock(RedisConnectionFactory.class);
        StringRedisTemplate customStringRedisTemplate = mock(StringRedisTemplate.class);

        runner.withPropertyValues("meta.common.storage.redis.enabled=true")
                .withBean("stringRedisTemplate", StringRedisTemplate.class, () -> customStringRedisTemplate)
                .withBean(RedisConnectionFactory.class, () -> connectionFactory)
                .withConfiguration(AutoConfigurations.of(RedisCacheAutoConfiguration.class, RedisAutoConfiguration.class))
                .run(context -> {
                    assertThat(context.getBean("stringRedisTemplate")).isSameAs(customStringRedisTemplate);
                    assertThat(context.getBean("redisTemplate")).isInstanceOf(RedisTemplate.class);
                    assertThat(context.getBean("redisTemplate")).isNotSameAs(customStringRedisTemplate);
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
                .withConfiguration(AutoConfigurations.of(RedisCacheAutoConfiguration.class, RedisAutoConfiguration.class))
                .run(context -> {
                    assertThat(context.getBean(RedisConnectionFactory.class)).isSameAs(connectionFactory);
                    assertThat(context).hasSingleBean(DistributedCacheService.class);
                    assertThat(context).hasSingleBean(TokenBlacklistService.class);
                });
    }

    @Test
    void redisHelpersRemainAvailableWithoutOptionalCaffeineSupport() {
        RedisConnectionFactory connectionFactory = mock(RedisConnectionFactory.class);
        RedisTemplate<String, Object> redisTemplate = mock(RedisTemplate.class);
        StringRedisTemplate stringRedisTemplate = mock(StringRedisTemplate.class);

        new ApplicationContextRunner()
                .withClassLoader(new org.springframework.boot.test.context.FilteredClassLoader(
                        "com.github.benmanes.caffeine"))
                .withPropertyValues("meta.common.storage.redis.enabled=true")
                .withBean(RedisConnectionFactory.class, () -> connectionFactory)
                .withBean(RedisTemplate.class, () -> redisTemplate)
                .withBean(StringRedisTemplate.class, () -> stringRedisTemplate)
                .withConfiguration(AutoConfigurations.of(RedisCacheAutoConfiguration.class, RedisAutoConfiguration.class))
                .run(context -> {
                    assertThat(context).doesNotHaveBean(DistributedCacheService.class);
                    assertThat(context).hasSingleBean(TokenBlacklistService.class);
                });
    }

    @Test
    void elasticsearchDefaultClientUsesManagedRestClient() {
        runner.withPropertyValues(
                        "meta.common.storage.elasticsearch.enabled=true",
                        "elasticsearch.hosts=127.0.0.1:1")
                .withConfiguration(AutoConfigurations.of(ElasticsearchAutoConfiguration.class))
                .run(context -> {
                    assertThat(context).hasSingleBean(RestClient.class);
                    assertThat(context).hasSingleBean(ElasticsearchClient.class);
                    assertThat(context).hasSingleBean(ElasticsearchOperations.class);
                });
    }

    @Test
    void customElasticsearchOperationsPreventDefaultClientCreation() {
        ElasticsearchOperations custom = mock(ElasticsearchOperations.class);
        runner.withPropertyValues("meta.common.storage.elasticsearch.enabled=true")
                .withBean(ElasticsearchOperations.class, () -> custom)
                .withConfiguration(AutoConfigurations.of(ElasticsearchAutoConfiguration.class))
                .run(context -> {
                    assertThat(context.getBean(ElasticsearchOperations.class)).isSameAs(custom);
                    assertThat(context).doesNotHaveBean(ElasticsearchClient.class);
                    assertThat(context).doesNotHaveBean(RestClient.class);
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
                    assertThat(context).doesNotHaveBean(RestClient.class);
                    assertThat(context.getBean(ElasticsearchService.class)).isNotNull();
                });
    }

    @Test
    void rocketMqHelpersAreNotCreatedWithoutRoleSpecificOptIn() {
        runner.withPropertyValues("meta.common.storage.rocketmq.enabled=true")
                .withConfiguration(AutoConfigurations.of(RocketMQAutoConfiguration.class))
                .run(context -> {
                    assertThat(context).doesNotHaveBean(MQProducer.class);
                    assertThat(context).doesNotHaveBean(MQConsumer.class);
                });
    }

    @Test
    void rocketMqProducerCanBeEnabledWithoutCreatingAConsumer() {
        runner.withPropertyValues(
                        "meta.common.storage.rocketmq.enabled=true",
                        "meta.common.storage.rocketmq.producer.enabled=true",
                        "rocketmq.client.namesrv=127.0.0.1:9876")
                .withConfiguration(AutoConfigurations.of(RocketMQAutoConfiguration.class))
                .run(context -> {
                    assertThat(context).hasSingleBean(MQProducer.class);
                    assertThat(context).doesNotHaveBean(MQConsumer.class);
                });
    }

    @Test
    void rocketMqConsumerCanBeEnabledWithoutCreatingAProducer() {
        runner.withPropertyValues(
                        "meta.common.storage.rocketmq.enabled=true",
                        "meta.common.storage.rocketmq.consumer.enabled=true",
                        "rocketmq.client.namesrv=127.0.0.1:9876")
                .withConfiguration(AutoConfigurations.of(RocketMQAutoConfiguration.class))
                .run(context -> {
                    assertThat(context).doesNotHaveBean(MQProducer.class);
                    assertThat(context).hasSingleBean(MQConsumer.class);
                });
    }

    @Test
    void rocketMqChildSwitchesBindToTypedStorageProperties() {
        runner.withPropertyValues(
                        "meta.common.storage.rocketmq.enabled=true",
                        "meta.common.storage.rocketmq.producer.enabled=true",
                        "rocketmq.client.namesrv=127.0.0.1:9876")
                .withConfiguration(AutoConfigurations.of(RocketMQAutoConfiguration.class))
                .run(context -> {
                    CommonStorageProperties properties = context.getBean(CommonStorageProperties.class);
                    assertThat(properties.getRocketmq().isEnabled()).isTrue();
                    assertThat(properties.getRocketmq().getProducer().isEnabled()).isTrue();
                    assertThat(properties.getRocketmq().getConsumer().isEnabled()).isFalse();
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
    void minioRequiresExplicitCredentialsWhenSelected() {
        runner.withPropertyValues(
                        "meta.common.storage.object.enabled=true",
                        "storage.type=minio")
                .withConfiguration(AutoConfigurations.of(
                        org.springframework.boot.autoconfigure.context.PropertyPlaceholderAutoConfiguration.class,
                        MinioStorageAutoConfiguration.class))
                .run(context -> assertThat(context).hasFailed());
    }

    @Test
    void minioCreatesItsClientOnlyAfterExplicitCredentialsAreProvided() {
        runner.withPropertyValues(
                        "meta.common.storage.object.enabled=true",
                        "storage.type=minio",
                        "minio.accessKey=test-access",
                        "minio.secretKey=test-secret")
                .withConfiguration(AutoConfigurations.of(MinioStorageAutoConfiguration.class))
                .run(context -> {
                    assertThat(context).hasSingleBean(MinioClient.class);
                    assertThat(context).hasSingleBean(StorageService.class);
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
    void customMinioClientDoesNotRequireDefaultCredentials() {
        MinioClient custom = mock(MinioClient.class);
        runner.withPropertyValues(
                        "meta.common.storage.object.enabled=true",
                        "storage.type=minio")
                .withBean(MinioClient.class, () -> custom)
                .withConfiguration(AutoConfigurations.of(MinioStorageAutoConfiguration.class))
                .run(context -> {
                    assertThat(context.getBean(MinioClient.class)).isSameAs(custom);
                    assertThat(context).hasSingleBean(StorageService.class);
                });
    }

    @Test
    void customStorageServicePreventsMinioClientCreation() {
        StorageService custom = mock(StorageService.class);
        runner.withPropertyValues(
                        "meta.common.storage.object.enabled=true",
                        "storage.type=minio")
                .withBean(StorageService.class, () -> custom)
                .withConfiguration(AutoConfigurations.of(MinioStorageAutoConfiguration.class))
                .run(context -> {
                    assertThat(context.getBean(StorageService.class)).isSameAs(custom);
                    assertThat(context).doesNotHaveBean(MinioClient.class);
                });
    }

    @Test
    void s3RequiresAnExplicitRegionWhenSelected() {
        runner.withPropertyValues(
                        "meta.common.storage.object.enabled=true",
                        "storage.type=s3")
                .withConfiguration(AutoConfigurations.of(S3StorageAutoConfiguration.class))
                .run(context -> assertThat(context).hasFailed());
    }

    @Test
    void s3CreatesItsClientWithTheServiceRegion() {
        runner.withPropertyValues(
                        "meta.common.storage.object.enabled=true",
                        "storage.type=s3",
                        "aws.region=us-east-1")
                .withConfiguration(AutoConfigurations.of(S3StorageAutoConfiguration.class))
                .run(context -> {
                    assertThat(context).hasSingleBean(S3Client.class);
                    assertThat(context).hasSingleBean(StorageService.class);
                });
    }

    @Test
    void customS3ClientDoesNotRequireDefaultRegion() {
        S3Client custom = mock(S3Client.class);
        runner.withPropertyValues(
                        "meta.common.storage.object.enabled=true",
                        "storage.type=s3")
                .withBean(S3Client.class, () -> custom)
                .withConfiguration(AutoConfigurations.of(S3StorageAutoConfiguration.class))
                .run(context -> {
                    assertThat(context.getBean(S3Client.class)).isSameAs(custom);
                    assertThat(context).hasSingleBean(StorageService.class);
                });
    }

    @Test
    void customStorageServicePreventsS3ClientCreation() {
        StorageService custom = mock(StorageService.class);
        runner.withPropertyValues(
                        "meta.common.storage.object.enabled=true",
                        "storage.type=s3")
                .withBean(StorageService.class, () -> custom)
                .withConfiguration(AutoConfigurations.of(S3StorageAutoConfiguration.class))
                .run(context -> {
                    assertThat(context.getBean(StorageService.class)).isSameAs(custom);
                    assertThat(context).doesNotHaveBean(S3Client.class);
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

    @Configuration(proxyBeanMethods = false)
    @EnableConfigurationProperties(DataSourceProperties.class)
    static class DataSourcePropertiesConfiguration {
    }
}
