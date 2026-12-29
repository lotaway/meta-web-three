package com.metawebthree.common.cloud;

import org.springframework.web.multipart.MultipartFile;

public interface StorageService {

    /**
     * Uploads a file.
     * @param file File to upload.
     * @return Public URL of the stored file.
     */
    String uploadFile(MultipartFile file);

    /**
     * Uploads a file with a specified name.
     * @param file File to upload.
     * @param fileName Requested file name.
     * @return Public URL of the stored file.
     */
    String uploadFile(MultipartFile file, String fileName);

    /**
     * Deletes a file.
     * @param objectName Object key or path.
     */
    void deleteFile(String objectName);

    /**
     * Returns the file URL.
     * @param objectName Object key or path.
     * @return Public URL of the file.
     */
    String getFileUrl(String objectName);

    /**
     * Reads file contents.
     * @param objectName Object key or path.
     * @return File contents.
     */
    byte[] getFile(String objectName);

    /**
     * Checks whether a file exists.
     * @param objectName Object key or path.
     * @return Whether the file exists.
     */
    boolean fileExists(String objectName);

    enum StorageType {
        LOCAL,
        MINIO,
        S3
    }
}
