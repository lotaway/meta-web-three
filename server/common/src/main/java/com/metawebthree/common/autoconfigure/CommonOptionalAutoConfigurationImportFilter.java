package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfigurationImportFilter;
import org.springframework.boot.autoconfigure.AutoConfigurationMetadata;
import org.springframework.core.env.Environment;
import org.springframework.core.env.EnvironmentAware;

public class CommonOptionalAutoConfigurationImportFilter implements AutoConfigurationImportFilter, EnvironmentAware {

    private Environment environment;

    @Override
    public void setEnvironment(Environment environment) {
        this.environment = environment;
    }

    @Override
    public boolean[] match(String[] autoConfigurationClasses, AutoConfigurationMetadata autoConfigurationMetadata) {
        boolean databaseEnabled = environment.getProperty("meta.common.storage.database.enabled", Boolean.class, false);
        boolean redisEnabled = environment.getProperty("meta.common.storage.redis.enabled", Boolean.class, false);
        boolean schedulerEnabled = environment.getProperty("meta.common.features.scheduler.enabled", Boolean.class, false);
        boolean kafkaEnabled = environment.getProperty("meta.common.storage.kafka.enabled", Boolean.class, false);
        boolean rocketmqEnabled = environment.getProperty("meta.common.storage.rocketmq.enabled", Boolean.class, false);
        boolean[] matches = new boolean[autoConfigurationClasses.length];

        for (int i = 0; i < autoConfigurationClasses.length; i++) {
            String candidate = autoConfigurationClasses[i];
            boolean jdbcAutoConfiguration = candidate.startsWith("org.springframework.boot.autoconfigure.jdbc.")
                    || candidate.startsWith("org.springframework.boot.autoconfigure.orm.jpa.")
                    || candidate.startsWith("org.springframework.boot.autoconfigure.data.jdbc.")
                    || candidate.startsWith("org.springframework.boot.autoconfigure.data.jpa.")
                    || candidate.startsWith("com.baomidou.mybatisplus.autoconfigure.");
            boolean redisAutoConfiguration = candidate.startsWith("org.springframework.boot.autoconfigure.data.redis.")
                    || candidate.startsWith("org.springframework.boot.actuate.autoconfigure.data.redis.");
            boolean quartzAutoConfiguration = candidate.equals("org.springframework.boot.autoconfigure.quartz.QuartzAutoConfiguration");
            boolean kafkaAutoConfiguration = candidate.equals("org.springframework.boot.autoconfigure.kafka.KafkaAutoConfiguration");
            boolean rocketmqAutoConfiguration = candidate.startsWith("org.apache.rocketmq.spring.autoconfigure.");
            matches[i] = (!jdbcAutoConfiguration || databaseEnabled)
                    && (!redisAutoConfiguration || redisEnabled)
                    && (!quartzAutoConfiguration || schedulerEnabled)
                    && (!kafkaAutoConfiguration || kafkaEnabled)
                    && (!rocketmqAutoConfiguration || rocketmqEnabled);
        }

        return matches;
    }
}
