package com.metawebthree.common.config;

import org.springframework.context.ApplicationContextInitializer;
import org.springframework.context.ConfigurableApplicationContext;
import org.springframework.core.env.ConfigurableEnvironment;
import org.springframework.core.env.MutablePropertySources;
import org.springframework.core.env.PropertiesPropertySource;
import org.springframework.core.env.StandardEnvironment;
import org.springframework.core.io.ClassPathResource;
import org.springframework.core.io.FileSystemResource;
import org.springframework.core.io.Resource;
import org.springframework.beans.factory.config.YamlPropertiesFactoryBean;

import lombok.extern.slf4j.Slf4j;

import java.util.Properties;

@Slf4j
public class LocalConfig implements ApplicationContextInitializer<ConfigurableApplicationContext> {
    
    @Override
    public void initialize(ConfigurableApplicationContext applicationContext) {
        ConfigurableEnvironment environment = applicationContext.getEnvironment();
        Resource config = findLocalConfig();
        if (!config.exists()) {
            log.info("No application-common-local.yml found");
            return;
        }
        Properties properties = loadProperties(config);
        if (properties.isEmpty()) {
            log.warn("Local configuration contains no properties");
            return;
        }
        registerProperties(environment, properties);
        log.info("Loaded {} local configuration properties", properties.size());
    }

    private Resource findLocalConfig() {
        Resource classpath = new ClassPathResource("application-common-local.yml");
        return classpath.exists() ? classpath : new FileSystemResource("application-common-local.yml");
    }

    private Properties loadProperties(Resource config) {
        YamlPropertiesFactoryBean yamlFactory = new YamlPropertiesFactoryBean();
        yamlFactory.setResources(config);
        Properties properties = yamlFactory.getObject();
        return properties == null ? new Properties() : properties;
    }

    private void registerProperties(ConfigurableEnvironment environment, Properties properties) {
        MutablePropertySources sources = environment.getPropertySources();
        if (sources.contains("localConfig")) sources.remove("localConfig");
        sources.addAfter(StandardEnvironment.SYSTEM_ENVIRONMENT_PROPERTY_SOURCE_NAME,
                new PropertiesPropertySource("localConfig", properties));
    }

}