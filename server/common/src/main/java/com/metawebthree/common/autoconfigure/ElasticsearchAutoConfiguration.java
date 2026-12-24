package com.metawebthree.common.autoconfigure;

import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Import;

import co.elastic.clients.elasticsearch.ElasticsearchClient;
import com.metawebthree.common.elasticsearch.ElasticsearchConfig;
import com.metawebthree.common.elasticsearch.ElasticsearchOperations;
import com.metawebthree.common.elasticsearch.ElasticsearchService;

@AutoConfiguration
@ConditionalOnClass(ElasticsearchClient.class)
@ConditionalOnProperty(prefix = "meta.common.storage.elasticsearch", name = "enabled", havingValue = "true")
@EnableConfigurationProperties(CommonStorageProperties.class)
@Import(ElasticsearchConfig.class)
public class ElasticsearchAutoConfiguration {

    @Bean
    @ConditionalOnBean(ElasticsearchClient.class)
    @ConditionalOnMissingBean(ElasticsearchOperations.class)
    ElasticsearchService elasticsearchService(ElasticsearchClient client) {
        return new ElasticsearchService(client);
    }
}
