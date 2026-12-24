package com.metawebthree.common.autoconfigure;

import org.quartz.Scheduler;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Import;

import com.metawebthree.common.services.QuartzManager;

@AutoConfiguration
@ConditionalOnClass(Scheduler.class)
@ConditionalOnProperty(prefix = "meta.common.features.scheduler", name = "enabled", havingValue = "true")
@Import(QuartzManager.class)
public class QuartzAutoConfiguration {
}
