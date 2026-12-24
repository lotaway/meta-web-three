package com.metawebthree.common.autoconfigure;

import java.util.Map;

import org.junit.jupiter.api.Test;
import org.springframework.core.env.MapPropertySource;
import org.springframework.core.env.StandardEnvironment;

import static org.assertj.core.api.Assertions.assertThat;

class CommonOptionalAutoConfigurationImportFilterTest {

    @Test
    void excludesOptionalExternalClientAutoConfigurationsByDefault() {
        CommonOptionalAutoConfigurationImportFilter filter = new CommonOptionalAutoConfigurationImportFilter();
        filter.setEnvironment(new StandardEnvironment());

        boolean[] matches = filter.match(new String[] {
                "org.springframework.boot.autoconfigure.data.redis.RedisAutoConfiguration",
                "org.springframework.boot.actuate.autoconfigure.data.redis.RedisHealthContributorAutoConfiguration",
                "org.springframework.boot.actuate.autoconfigure.data.redis.RedisReactiveHealthContributorAutoConfiguration",
                "org.springframework.boot.autoconfigure.kafka.KafkaAutoConfiguration",
                "org.springframework.boot.autoconfigure.quartz.QuartzAutoConfiguration",
                "org.apache.rocketmq.spring.autoconfigure.RocketMQAutoConfiguration",
                "org.springframework.boot.autoconfigure.jdbc.DataSourceAutoConfiguration",
                "com.baomidou.mybatisplus.autoconfigure.MybatisPlusAutoConfiguration"
        }, null);

        assertThat(matches).containsExactly(false, false, false, false, false, false, true, true);
    }

    @Test
    void enablesSelectedExternalAutoConfigurationsWithoutBlockingServiceOwnedDatabase() {
        StandardEnvironment environment = new StandardEnvironment();
        environment.getPropertySources().addFirst(new MapPropertySource("test", Map.of(
                "meta.common.storage.database.enabled", "false",
                "meta.common.storage.redis.enabled", "true",
                "meta.common.features.scheduler.enabled", "true",
                "meta.common.storage.rocketmq.enabled", "true"
        )));

        CommonOptionalAutoConfigurationImportFilter filter = new CommonOptionalAutoConfigurationImportFilter();
        filter.setEnvironment(environment);

        boolean[] matches = filter.match(new String[] {
                "org.springframework.boot.autoconfigure.data.redis.RedisAutoConfiguration",
                "org.springframework.boot.actuate.autoconfigure.data.redis.RedisHealthContributorAutoConfiguration",
                "org.springframework.boot.actuate.autoconfigure.data.redis.RedisReactiveHealthContributorAutoConfiguration",
                "org.springframework.boot.autoconfigure.kafka.KafkaAutoConfiguration",
                "org.springframework.boot.autoconfigure.quartz.QuartzAutoConfiguration",
                "org.apache.rocketmq.spring.autoconfigure.RocketMQAutoConfiguration",
                "org.springframework.boot.autoconfigure.jdbc.DataSourceAutoConfiguration",
                "com.baomidou.mybatisplus.autoconfigure.MybatisPlusAutoConfiguration"
        }, null);

        assertThat(matches).containsExactly(true, true, true, false, true, true, true, true);
    }
}
