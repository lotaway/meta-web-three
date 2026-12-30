package com.metawebthree.common.cloud;

import software.amazon.awssdk.core.sync.RequestBody;
import software.amazon.awssdk.core.ResponseInputStream;
import software.amazon.awssdk.services.s3.model.GetObjectResponse;
import software.amazon.awssdk.services.s3.S3Client;
import software.amazon.awssdk.services.s3.model.ObjectCannedACL;
import software.amazon.awssdk.services.s3.model.PutObjectRequest;
import software.amazon.awssdk.services.s3.model.PutObjectResponse;
import software.amazon.awssdk.services.s3.model.S3Exception;

import java.io.IOException;
import java.util.Optional;

import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;

@Slf4j
@ConditionalOnProperty(name = "storage.type", havingValue = "s3")
@ConditionalOnProperty(prefix = "meta.common.storage.object", name = "enabled", havingValue = "true")
@ConditionalOnMissingBean(StorageService.class)
@RequiredArgsConstructor
public class DefaultS3Service {

    private final S3Client s3Client;

    public S3Client getS3Client() {
        return s3Client;
    }

    public PutObjectResponse putObject(String bucketName, String key, byte[] content) {
        return s3Client.putObject(builder -> builder.bucket(bucketName).key(key), RequestBody.fromBytes(content));
    }

    public PutObjectResponse updateObject(String bucketName, String key, byte[] content) {
        return putObject(bucketName, key, content);
    }

    public Optional<byte[]> getObject(String bucketName, String key) {
        try (ResponseInputStream<GetObjectResponse> stream =
                     s3Client.getObject(builder -> builder.bucket(bucketName).key(key))) {
            return Optional.of(stream.readAllBytes());
        } catch (S3Exception exception) {
            if (exception.statusCode() == 404) return Optional.empty();
            throw exception;
        } catch (IOException exception) {
            throw new IllegalStateException("Failed to read object from S3", exception);
        }
    }

    public void deleteObject(String bucketName, String key) {
        s3Client.deleteObject(builder -> builder.bucket(bucketName).key(key));
    }

    public String uploadExcel(String bucketName, byte[] excelBytes, String fileName) {
        return uploadExcel(bucketName, excelBytes, fileName, false);
    }

    public String uploadExcel(String bucketName, byte[] excelBytes, String fileName, boolean isPublic) {
        try {
            RequestBody requestBody = RequestBody.fromBytes(excelBytes);
            PutObjectRequest.Builder requestBuilder = PutObjectRequest.builder()
                    .bucket(bucketName)
                    .key(fileName)
                    .contentType("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet");
            if (isPublic) requestBuilder.acl(ObjectCannedACL.PUBLIC_READ);
            PutObjectRequest putObjectRequest = requestBuilder.build();
            s3Client.putObject(putObjectRequest, requestBody);
            String fileUrl = getFileUrl(bucketName, fileName);
            log.info("Excel file uploaded to S3: {}", fileUrl);
            return fileUrl;
        } catch (Exception e) {
            log.error("Failed to upload Excel file to S3", e);
            throw new RuntimeException("Failed to upload Excel file to S3", e);
        }
    }

    public String getFileUrl(String bucketName, String fileName) {
        return String.format("https://%s.s3.amazonaws.com/%s", bucketName, fileName);
    }

    public boolean fileExists(String bucketName, String key) {
        try {
            s3Client.headObject(builder -> builder.bucket(bucketName).key(key));
            return true;
        } catch (S3Exception exception) {
            if (exception.statusCode() == 404) return false;
            throw exception;
        }
    }

    public Optional<String> getFileUrlWithCheck(String bucketName, String fileName) {
        return fileExists(bucketName, fileName)
                ? Optional.of(getFileUrl(bucketName, fileName))
                : Optional.empty();
    }
}
