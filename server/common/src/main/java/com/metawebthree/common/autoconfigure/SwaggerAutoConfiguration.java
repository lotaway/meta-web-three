package com.metawebthree.common.autoconfigure;

import com.metawebthree.common.config.SwaggerConfig;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.context.annotation.Import;

@AutoConfiguration
@ConditionalOnClass(name = "io.swagger.v3.oas.models.OpenAPI")
@Import(SwaggerConfig.class)
public class SwaggerAutoConfiguration {
}
