package com.metawebthree.common.cloud;

import lombok.RequiredArgsConstructor;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.web.multipart.MultipartFile;

@ConditionalOnProperty(name = "storage.type", havingValue = "minio")
@ConditionalOnProperty(prefix = "meta.common.storage.object", name = "enabled", havingValue = "true")
@ConditionalOnMissingBean(StorageService.class)
@RequiredArgsConstructor
public class MinioStorageService implements StorageService {

    private final MinioService minioService;

    @Override
    public String uploadFile(MultipartFile file) {
        return minioService.uploadFile(file);
    }

    @Override
    public String uploadFile(MultipartFile file, String fileName) {
        return minioService.uploadFile(file, fileName);
    }

    @Override
    public void deleteFile(String objectName) {
        minioService.deleteFile(objectName);
    }

    @Override
    public String getFileUrl(String objectName) {
        return minioService.getFileUrl(objectName);
    }

    @Override
    public byte[] getFile(String objectName) {
        return minioService.getFile(objectName);
    }

    @Override
    public boolean fileExists(String objectName) {
        return minioService.fileExists(objectName);
    }
}
