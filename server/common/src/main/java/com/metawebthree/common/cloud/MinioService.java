package com.metawebthree.common.cloud;

import io.minio.BucketExistsArgs;
import io.minio.GetObjectArgs;
import io.minio.MakeBucketArgs;
import io.minio.MinioClient;
import io.minio.PutObjectArgs;
import io.minio.RemoveObjectArgs;
import io.minio.StatObjectArgs;
import io.minio.errors.ErrorResponseException;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.web.multipart.MultipartFile;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.text.SimpleDateFormat;
import java.util.Date;

@Slf4j
@ConditionalOnProperty(name = "storage.type", havingValue = "minio")
@ConditionalOnProperty(prefix = "meta.common.storage.object", name = "enabled", havingValue = "true")
@ConditionalOnMissingBean(StorageService.class)
@RequiredArgsConstructor
public class MinioService {

    private final MinioClient minioClient;
    private final MinioConfig minioConfig;

    public String uploadFile(MultipartFile file) {
        return uploadFile(file, file.getOriginalFilename());
    }

    public String uploadFile(MultipartFile file, String fileName) {
        String objectName = createObjectName(fileName);
        try {
            ensureBucketExists();
            uploadObject(file, objectName);
            log.info("File uploaded successfully: {}", objectName);
            return getFileUrl(objectName);
        } catch (Exception e) {
            log.error("Failed to upload file to MinIO", e);
            throw new RuntimeException("Failed to upload file to MinIO: " + e.getMessage(), e);
        }
    }

    private String createObjectName(String fileName) {
        String resolvedFileName = StorageFileNames.normalize(fileName);
        SimpleDateFormat dateFormat = new SimpleDateFormat("yyyyMMdd");
        return dateFormat.format(new Date()) + "/" + System.currentTimeMillis() + "_" + resolvedFileName;
    }

    private void ensureBucketExists() throws Exception {
        boolean exists = minioClient.bucketExists(
                BucketExistsArgs.builder().bucket(minioConfig.getBucketName()).build());
        if (exists) return;
        log.info("Creating bucket: {}", minioConfig.getBucketName());
        minioClient.makeBucket(
                MakeBucketArgs.builder().bucket(minioConfig.getBucketName()).build());
    }

    private void uploadObject(MultipartFile file, String objectName) throws Exception {
        try (InputStream inputStream = file.getInputStream()) {
            minioClient.putObject(
                    PutObjectArgs.builder()
                            .bucket(minioConfig.getBucketName())
                            .object(objectName)
                            .contentType(file.getContentType())
                            .stream(inputStream, file.getSize(), -1)
                            .build());
        }
    }

    public void deleteFile(String objectName) {
        try {
            String key = extractObjectKey(objectName);
            minioClient.removeObject(
                    RemoveObjectArgs.builder()
                            .bucket(minioConfig.getBucketName())
                            .object(key)
                            .build());

            log.info("File deleted successfully: {}", key);
        } catch (Exception e) {
            log.error("Failed to delete file from MinIO", e);
            throw new RuntimeException("Failed to delete file from MinIO: " + e.getMessage(), e);
        }
    }

    public String getFileUrl(String objectName) {
        String key = extractObjectKey(objectName);
        return minioConfig.getEndpoint() + "/" + minioConfig.getBucketName() + "/" + key;
    }

    private String extractObjectKey(String objectName) {
        if (objectName == null || objectName.isBlank()) {
            throw new IllegalArgumentException("Storage object name must not be blank");
        }
        String endpoint = minioConfig.getEndpoint().replaceAll("/+$", "");
        String urlPrefix = endpoint + "/" + minioConfig.getBucketName() + "/";
        return objectName.startsWith(urlPrefix)
                ? objectName.substring(urlPrefix.length())
                : objectName;
    }

    public byte[] getFile(String objectName) {
        String key = extractObjectKey(objectName);
        try {
            return readObject(key);
        } catch (ErrorResponseException e) {
            if (e.errorResponse() != null && "NoSuchKey".equals(e.errorResponse().code())) return null;
            log.error("Failed to get file from MinIO: {}", key, e);
            throw new IllegalStateException("Failed to get file from MinIO", e);
        } catch (Exception e) {
            log.error("Failed to get file from MinIO: {}", key, e);
            throw new IllegalStateException("Failed to get file from MinIO", e);
        }
    }

    private byte[] readObject(String objectName) throws Exception {
        GetObjectArgs args = GetObjectArgs.builder()
                .bucket(minioConfig.getBucketName())
                .object(objectName)
                .build();
        try (InputStream stream = minioClient.getObject(args)) {
            return readStream(stream);
        }
    }

    private byte[] readStream(InputStream stream) throws Exception {
        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        byte[] data = new byte[8192];
        int count;
        while ((count = stream.read(data)) != -1) buffer.write(data, 0, count);
        return buffer.toByteArray();
    }

    public boolean fileExists(String objectName) {
        String key = extractObjectKey(objectName);
        try {
            minioClient.statObject(
                    StatObjectArgs.builder()
                            .bucket(minioConfig.getBucketName())
                            .object(key)
                            .build());
            return true;
        } catch (ErrorResponseException e) {
            if (e.errorResponse() != null && "NoSuchKey".equals(e.errorResponse().code())) {
                return false;
            }
            throw new IllegalStateException("Failed to check MinIO object existence: " + key, e);
        } catch (Exception e) {
            throw new IllegalStateException("Failed to check MinIO object existence: " + key, e);
        }
    }
}
