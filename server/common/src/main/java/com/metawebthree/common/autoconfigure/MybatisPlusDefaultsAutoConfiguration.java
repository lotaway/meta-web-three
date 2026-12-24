package com.metawebthree.common.autoconfigure;

import com.baomidou.mybatisplus.extension.plugins.MybatisPlusInterceptor;
import com.metawebthree.common.config.MybatisPlusDefaultConfig;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;

@AutoConfiguration(after = DatabaseAutoConfiguration.class)
@ConditionalOnClass(MybatisPlusInterceptor.class)
@ConditionalOnProperty(prefix = "meta.common.storage.database", name = "enabled", havingValue = "true")
public class MybatisPlusDefaultsAutoConfiguration extends MybatisPlusDefaultConfig {
}
