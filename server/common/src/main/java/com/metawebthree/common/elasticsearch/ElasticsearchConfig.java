package com.metawebthree.common.elasticsearch;

import co.elastic.clients.elasticsearch.ElasticsearchClient;
import co.elastic.clients.json.jackson.JacksonJsonpMapper;
import co.elastic.clients.transport.ElasticsearchTransport;
import co.elastic.clients.transport.rest_client.RestClientTransport;
import org.apache.http.HttpHost;
import org.elasticsearch.client.RestClient;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
@ConditionalOnClass(name = {
        "co.elastic.clients.elasticsearch.ElasticsearchClient",
        "org.elasticsearch.client.RestClient",
        "co.elastic.clients.transport.rest_client.RestClientTransport"
})
@ConditionalOnProperty(prefix = "meta.common.storage.elasticsearch", name = "enabled", havingValue = "true")
public class ElasticsearchConfig {

    @Value("${elasticsearch.hosts:localhost:9200}")
    private String hosts;

    @Bean(destroyMethod = "close")
    @ConditionalOnMissingBean({RestClient.class, ElasticsearchClient.class, ElasticsearchOperations.class})
    public RestClient elasticsearchRestClient() {
        return RestClient.builder(parseHosts(hosts)).build();
    }

    @Bean
    @ConditionalOnMissingBean({ElasticsearchClient.class, ElasticsearchOperations.class})
    public ElasticsearchClient elasticsearchClient(RestClient restClient) {
        ElasticsearchTransport transport = new RestClientTransport(restClient, new JacksonJsonpMapper());
        return new ElasticsearchClient(transport);
    }

    private HttpHost[] parseHosts(String hosts) {
        String[] hostArray = hosts.split(",");
        HttpHost[] httpHosts = new HttpHost[hostArray.length];
        for (int i = 0; i < hostArray.length; i++) {
            String[] parts = hostArray[i].trim().split(":");
            httpHosts[i] = new HttpHost(parts[0], Integer.parseInt(parts[1]));
        }
        return httpHosts;
    }
}
