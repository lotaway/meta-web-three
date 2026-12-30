package com.metawebthree.common.cloud;

import lombok.extern.slf4j.Slf4j;
import org.apache.commons.io.FileUtils;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.web.multipart.MultipartFile;

import java.io.File;
import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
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
            String safeFileName = normalizeFileName(fileName);
            SimpleDateFormat sdf = new SimpleDateFormat("yyyyMMdd");
            String datePath = sdf.format(new Date());
            String objectName = datePath + "/" + System.currentTimeMillis() + "_" + safeFileName;
            File destFile = resolveFile(objectName);
            FileUtils.forceMkdir(destFile.getParentFile());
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
            File file = resolveFile(objectName);
            if (file.isFile()) {
                FileUtils.forceDelete(file);
                log.info("File deleted successfully: {}", objectName);
            } else if (file.exists()) {
                throw new IllegalArgumentException("Storage object must be a file");
            } else {
                log.warn("File does not exist: {}", objectName);
            }
        } catch (IOException e) {
            log.error("Failed to delete file: {}", e.getMessage(), e);
            throw new RuntimeException("Failed to delete file: " + e.getMessage(), e);
        }
    }

    @Override
    public String getFileUrl(String objectName) {
        resolveFile(objectName);
        if (baseUrl != null && !baseUrl.isBlank()) {
            return baseUrl + "/" + objectName;
        }
        return "/upload/file/" + objectName;
    }

    @Override
    public byte[] getFile(String objectName) {
        try {
            File file = resolveFile(objectName);
            if (file.isFile()) {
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
        return resolveFile(objectName).isFile();
    }

    private File resolveFile(String objectName) {
        if (objectName == null || objectName.isBlank()) {
            throw new IllegalArgumentException("Storage object name must not be blank");
        }
        Path root = Paths.get(uploadPath).toAbsolutePath().normalize();
        Path target = root.resolve(objectName).normalize();
        if (!target.startsWith(root)) {
            throw new IllegalArgumentException("Storage object path is outside the configured directory");
        }
        return target.toFile();
    }

    private String normalizeFileName(String fileName) {
        if (fileName == null || fileName.isBlank()) {
            return "upload";
        }
        String normalized = fileName.replace('\\', '/');
        String safeFileName = normalized.substring(normalized.lastIndexOf('/') + 1);
        if (safeFileName.isBlank() || ".".equals(safeFileName) || "..".equals(safeFileName)) {
            throw new IllegalArgumentException("Invalid upload file name");
        }
        return safeFileName;
    }
}
