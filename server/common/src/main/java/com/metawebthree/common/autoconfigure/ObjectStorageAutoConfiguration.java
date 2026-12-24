package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Import;
import org.springframework.web.multipart.MultipartFile;

import com.metawebthree.common.cloud.LocalStorageService;

@AutoConfiguration
@ConditionalOnClass(MultipartFile.class)
@ConditionalOnProperty(prefix = "meta.common.storage.object", name = "enabled", havingValue = "true")
@Import(LocalStorageService.class)
public class ObjectStorageAutoConfiguration {
}
