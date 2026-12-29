package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.utils.RocksDBManager;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Bean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;

@AutoConfiguration
@ConditionalOnClass(name = "org.rocksdb.RocksDB")
@ConditionalOnProperty(prefix = "meta.common.features.rocksdb-manager", name = "enabled", havingValue = "true")
public class RocksDBManagerAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean
    RocksDBManager rocksDBManager() {
        return new RocksDBManager();
    }
}
