package com.metawebthree.common.cloud;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import jakarta.annotation.PostConstruct;
import lombok.extern.slf4j.Slf4j;
import software.amazon.awssdk.regions.Region;
import software.amazon.awssdk.services.s3.S3Client;

@Slf4j
@Configuration
@ConditionalOnClass(name = "software.amazon.awssdk.services.s3.S3Client")
@ConditionalOnMissingBean({DefaultS3Config.class, StorageService.class})
@ConditionalOnProperty(name = "storage.type", havingValue = "s3")
@ConditionalOnProperty(prefix = "meta.common.storage.object", name = "enabled", havingValue = "true")
public class DefaultS3Config {

    @Value("${aws.region}")
    protected String region;

    @Value("${aws.s3.buckets.name:metaserver}")
    protected String name;

    @PostConstruct
    public void init() {
        log.info("DefaultS3Config region: " + region + ", name: " + name);
    }

    @Bean(destroyMethod = "close")
    @ConditionalOnMissingBean(S3Client.class)
    public S3Client s3Client() {
        return S3Client.builder()
                .region(Region.of(this.region))
                .build();
    }

    public String getName() {
        return name;
    }

}
