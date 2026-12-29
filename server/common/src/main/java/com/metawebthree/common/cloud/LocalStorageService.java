package com.metawebthree.common.cloud;

import lombok.extern.slf4j.Slf4j;
import org.apache.commons.io.FileUtils;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.web.multipart.MultipartFile;

import java.io.File;
import java.io.IOException;
import java.text.SimpleDateFormat;
import java.util.Date;

@Slf4j
@ConditionalOnProperty(name = "storage.type", havingValue = "local", matchIfMissing = true)
@ConditionalOnProperty(prefix = "meta.common.storage.object", name = "enabled", havingValue = "true")
@ConditionalOnMissingBean(StorageService.class)
public class LocalStorageService implements StorageService {

    @Value("${upload.path:/upload/file/}")
    private String uploadPath;

    @Value("${upload.base-url:}")
    private String baseUrl;

    @Override
    public String uploadFile(MultipartFile file) {
        return uploadFile(file, file.getOriginalFilename());
    }

    @Override
    public String uploadFile(MultipartFile file, String fileName) {
        try {
            SimpleDateFormat sdf = new SimpleDateFormat("yyyyMMdd");
            String datePath = sdf.format(new Date());

            String objectName = datePath + "/" + System.currentTimeMillis() + "_" + fileName;
            File destFile = new File(uploadPath + objectName);

            File parentDir = destFile.getParentFile();
            if (!parentDir.exists()) {
                parentDir.mkdirs();
            }

            FileUtils.writeByteArrayToFile(destFile, file.getBytes());

            log.info("File uploaded successfully: {}", objectName);

            return getFileUrl(objectName);
        } catch (IOException e) {
            log.error("Failed to upload file: {}", e.getMessage(), e);
            throw new RuntimeException("Failed to upload file: " + e.getMessage(), e);
        }
    }

    @Override
    public void deleteFile(String objectName) {
        try {
            File file = new File(uploadPath + objectName);
            if (file.exists()) {
                file.delete();
                log.info("File deleted successfully: {}", objectName);
            } else {
                log.warn("File does not exist: {}", objectName);
            }
        } catch (Exception e) {
            log.error("Failed to delete file: {}", e.getMessage(), e);
            throw new RuntimeException("Failed to delete file: " + e.getMessage(), e);
        }
    }

    @Override
    public String getFileUrl(String objectName) {
        if (baseUrl != null && !baseUrl.isEmpty()) {
            return baseUrl + "/" + objectName;
        }
        return "/upload/file/" + objectName;
    }

    @Override
    public byte[] getFile(String objectName) {
        try {
            File file = new File(uploadPath + objectName);
            if (file.exists()) {
                return FileUtils.readFileToByteArray(file);
            }
            return null;
        } catch (IOException e) {
            log.error("Failed to read file: {}", e.getMessage(), e);
            throw new RuntimeException("Failed to read file: " + e.getMessage(), e);
        }
    }

    @Override
    public boolean fileExists(String objectName) {
        File file = new File(uploadPath + objectName);
        return file.exists();
    }
}
