package com.metaweb.datasource.pipeline.config;

import com.zaxxer.hikari.HikariDataSource;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DataSourceTransactionManager;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

@Configuration
public class EventLedgerConfig {

    @Bean(name = "eventLedgerDataSource", destroyMethod = "close")
    public HikariDataSource eventLedgerDataSource(
            @Value("${spring.datasource.url}") String url,
            @Value("${spring.datasource.username}") String username,
            @Value("${spring.datasource.password}") String password,
            @Value("${spring.datasource.hikari.maximum-pool-size:4}") int maximumPoolSize,
            @Value("${spring.datasource.hikari.minimum-idle:0}") int minimumIdle,
            @Value("${spring.datasource.hikari.connection-timeout:5000}") long connectionTimeout) {
        HikariDataSource dataSource = new HikariDataSource();
        dataSource.setPoolName("data-pipeline-event-ledger");
        dataSource.setJdbcUrl(url);
        dataSource.setUsername(username);
        dataSource.setPassword(password);
        dataSource.setMaximumPoolSize(maximumPoolSize);
        dataSource.setMinimumIdle(minimumIdle);
        dataSource.setConnectionTimeout(connectionTimeout);
        return dataSource;
    }

    @Bean(name = "eventLedgerJdbcTemplate")
    public JdbcTemplate eventLedgerJdbcTemplate(
            @org.springframework.beans.factory.annotation.Qualifier("eventLedgerDataSource")
            javax.sql.DataSource dataSource) {
        JdbcTemplate template = new JdbcTemplate(dataSource);
        template.setQueryTimeout(30);
        return template;
    }

    @Bean(name = "eventLedgerTransactionManager")
    public PlatformTransactionManager eventLedgerTransactionManager(
            @org.springframework.beans.factory.annotation.Qualifier("eventLedgerDataSource")
            javax.sql.DataSource dataSource) {
        return new DataSourceTransactionManager(dataSource);
    }

    @Bean(name = "eventLedgerTransactionTemplate")
    public TransactionTemplate eventLedgerTransactionTemplate(
            @org.springframework.beans.factory.annotation.Qualifier("eventLedgerTransactionManager")
            PlatformTransactionManager transactionManager) {
        TransactionTemplate template = new TransactionTemplate(transactionManager);
        template.setTimeout(360);
        return template;
    }
}
