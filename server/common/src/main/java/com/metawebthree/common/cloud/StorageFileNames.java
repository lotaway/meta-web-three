package com.metawebthree.common.cloud;

final class StorageFileNames {

    private StorageFileNames() {
    }

    static String normalize(String fileName) {
        if (fileName == null || fileName.isBlank()) return "upload";
        String normalized = fileName.replace('\\\\', '/');
        String safeFileName = normalized.substring(normalized.lastIndexOf('/') + 1);
        if (safeFileName.isBlank() || ".".equals(safeFileName) || "..".equals(safeFileName)) {
            throw new IllegalArgumentException("Invalid upload file name");
        }
        return safeFileName;
    }
}
