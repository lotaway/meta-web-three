package com.metawebthree.common.autoconfigure;

import software.amazon.awssdk.services.s3.S3Client;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.context.annotation.Import;

import com.metawebthree.common.cloud.StorageService;
import com.metawebthree.common.cloud.DefaultS3Config;
import com.metawebthree.common.cloud.DefaultS3Service;
import com.metawebthree.common.cloud.S3StorageService;

@AutoConfiguration
@ConditionalOnClass(S3Client.class)
@ConditionalOnProperty(prefix = "meta.common.storage.object", name = "enabled", havingValue = "true")
@ConditionalOnProperty(name = "storage.type", havingValue = "s3")
@ConditionalOnMissingBean(StorageService.class)
@Import({DefaultS3Config.class, DefaultS3Service.class, S3StorageService.class})
public class S3StorageAutoConfiguration {
}
