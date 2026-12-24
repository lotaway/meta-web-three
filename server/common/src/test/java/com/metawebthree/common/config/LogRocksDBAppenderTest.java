package com.metawebthree.common.config;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;

import static org.assertj.core.api.Assertions.assertThat;

class LogRocksDBAppenderTest {

    @TempDir
    Path tempDir;

    @Test
    void doesNotCreateRocksDbWhenDisabled() {
        Path databasePath = tempDir.resolve("disabled");
        LogRocksDBAppender appender = new LogRocksDBAppender();
        appender.setEnabled(false);
        appender.setLogPath(databasePath.toString());

        appender.start();
        appender.stop();

        assertThat(databasePath).doesNotExist();
    }
}
