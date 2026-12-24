package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.cloud.DefaultS3Config;
import com.metawebthree.common.cloud.MinioConfig;
import com.metawebthree.common.config.RedisCacheConfig;
import com.metawebthree.common.exception.Resilience4jExceptionHandler;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.FilteredClassLoader;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.boot.test.context.runner.WebApplicationContextRunner;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.ComponentScan;

import static org.assertj.core.api.Assertions.assertThat;

class OptionalIntegrationConfigurationClasspathTest {

    @Test
    void redisConfigurationIsSkippedWhenRedisClassesAreMissing() {
        new ApplicationContextRunner()
                .withClassLoader(new FilteredClassLoader("org.springframework.data.redis"))
                .withUserConfiguration(RedisConfigurationImport.class)
                .run(context -> assertThat(context).doesNotHaveBean(RedisCacheConfig.class));
    }

    @Test
    void minioConfigurationIsSkippedWhenMinioClassesAreMissing() {
        new ApplicationContextRunner()
                .withClassLoader(new FilteredClassLoader("io.minio"))
                .withUserConfiguration(MinioConfigurationImport.class)
                .run(context -> assertThat(context).doesNotHaveBean(MinioConfig.class));
    }

    @Test
    void resilience4jExceptionHandlerIsSkippedWhenOptionalClassesAreMissing() {
        new WebApplicationContextRunner()
                .withClassLoader(new FilteredClassLoader("io.github.resilience4j"))
                .withUserConfiguration(Resilience4jExceptionHandlerScan.class)
                .run(context -> assertThat(context).doesNotHaveBean(Resilience4jExceptionHandler.class));
    }

    @Test
    void s3ConfigurationIsSkippedWhenS3ClassesAreMissing() {
        new ApplicationContextRunner()
                .withClassLoader(new FilteredClassLoader("software.amazon.awssdk.services.s3"))
                .withUserConfiguration(S3ConfigurationImport.class)
                .run(context -> assertThat(context).doesNotHaveBean(DefaultS3Config.class));
    }

    @Configuration(proxyBeanMethods = false)
    @ComponentScan(basePackageClasses = Resilience4jExceptionHandler.class)
    static class Resilience4jExceptionHandlerScan {
    }

    @Configuration(proxyBeanMethods = false)
    @ComponentScan(basePackageClasses = RedisCacheConfig.class)
    static class RedisConfigurationImport {
    }

    @Configuration(proxyBeanMethods = false)
    @ComponentScan(basePackageClasses = MinioConfig.class)
    static class MinioConfigurationImport {
    }

    @Configuration(proxyBeanMethods = false)
    @ComponentScan(basePackageClasses = DefaultS3Config.class)
    static class S3ConfigurationImport {
    }
}
