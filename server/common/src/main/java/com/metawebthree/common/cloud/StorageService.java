package com.metawebthree.common.cloud;

import org.springframework.web.multipart.MultipartFile;

public interface StorageService {

    String uploadFile(MultipartFile file);

    String uploadFile(MultipartFile file, String fileName);

    void deleteFile(String objectName);

    String getFileUrl(String objectName);

    byte[] getFile(String objectName);

    boolean fileExists(String objectName);

    enum StorageType {
        LOCAL,
        MINIO,
        S3
    }
}
