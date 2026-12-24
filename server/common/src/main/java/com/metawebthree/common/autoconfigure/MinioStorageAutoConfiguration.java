package com.metawebthree.common.autoconfigure;

import io.minio.MinioClient;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.context.annotation.Import;

import com.metawebthree.common.cloud.StorageService;
import com.metawebthree.common.cloud.MinioConfig;
import com.metawebthree.common.cloud.MinioService;
import com.metawebthree.common.cloud.MinioStorageService;

@AutoConfiguration
@ConditionalOnClass(MinioClient.class)
@ConditionalOnProperty(prefix = "meta.common.storage.object", name = "enabled", havingValue = "true")
@ConditionalOnProperty(name = "storage.type", havingValue = "minio")
@ConditionalOnMissingBean(StorageService.class)
@Import({MinioConfig.class, MinioService.class, MinioStorageService.class})
public class MinioStorageAutoConfiguration {
}
