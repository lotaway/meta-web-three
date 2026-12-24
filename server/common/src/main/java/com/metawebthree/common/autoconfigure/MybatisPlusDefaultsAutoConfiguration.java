package com.metawebthree.common.autoconfigure;

import com.baomidou.mybatisplus.annotation.DbType;
import com.baomidou.mybatisplus.autoconfigure.ConfigurationCustomizer;
import com.baomidou.mybatisplus.core.handlers.MetaObjectHandler;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.baomidou.mybatisplus.extension.plugins.MybatisPlusInterceptor;
import com.baomidou.mybatisplus.extension.plugins.inner.PaginationInnerInterceptor;
import org.apache.ibatis.reflection.MetaObject;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Bean;

import java.sql.Timestamp;
import java.time.LocalDateTime;

@AutoConfiguration(after = DatabaseAutoConfiguration.class)
@ConditionalOnClass(name = "com.baomidou.mybatisplus.extension.plugins.MybatisPlusInterceptor")
@ConditionalOnProperty(prefix = "meta.common.storage.database", name = "enabled", havingValue = "true")
public class MybatisPlusDefaultsAutoConfiguration {

    @Bean
    @ConditionalOnMissingBean(MybatisPlusInterceptor.class)
    MybatisPlusInterceptor mybatisPlusInterceptor() {
        MybatisPlusInterceptor interceptor = new MybatisPlusInterceptor();
        interceptor.addInnerInterceptor(new PaginationInnerInterceptor(DbType.POSTGRE_SQL));
        return interceptor;
    }

    @Bean
    @ConditionalOnMissingBean(ConfigurationCustomizer.class)
    ConfigurationCustomizer configurationCustomizer() {
        return configuration -> configuration.setUseGeneratedShortKey(false);
    }

    @Bean
    @ConditionalOnMissingBean(MetaObjectHandler.class)
    MetaObjectHandler metaObjectHandler() {
        return new MetaObjectHandler() {
            @Override
            public void insertFill(MetaObject metaObject) {
                this.strictInsertFill(metaObject, "id", Long.class, IdWorker.getId());

                Timestamp timestamp = Timestamp.valueOf(LocalDateTime.now());
                this.strictInsertFill(metaObject, "createdAt", Timestamp.class, timestamp);
                this.strictInsertFill(metaObject, "createTime", Timestamp.class, timestamp);
                this.strictInsertFill(metaObject, "updatedAt", Timestamp.class, timestamp);
                this.strictInsertFill(metaObject, "updateTime", Timestamp.class, timestamp);
            }

            @Override
            public void updateFill(MetaObject metaObject) {
                Timestamp timestamp = Timestamp.valueOf(LocalDateTime.now());
                this.strictUpdateFill(metaObject, "updatedAt", Timestamp.class, timestamp);
                this.strictUpdateFill(metaObject, "updateTime", Timestamp.class, timestamp);
            }
        };
    }
}
