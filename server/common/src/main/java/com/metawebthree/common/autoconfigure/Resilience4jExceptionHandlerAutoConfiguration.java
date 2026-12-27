package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.exception.Resilience4jExceptionHandler;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnWebApplication;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Import;

@AutoConfiguration
@ConditionalOnClass(name = "io.github.resilience4j.ratelimiter.RequestNotPermitted")
@ConditionalOnProperty(prefix = "meta.common.features.resilience4j-exception-handler", name = "enabled", havingValue = "true")
@ConditionalOnWebApplication(type = ConditionalOnWebApplication.Type.SERVLET)
@Import(Resilience4jExceptionHandler.class)
public class Resilience4jExceptionHandlerAutoConfiguration {
}
