# Common Auto-Configuration

The `common` module provides reusable defaults. Adding it as a Maven dependency does not enable every integration.

## Servlet web baseline

`CommonWebAutoConfiguration` is loaded only for Servlet applications. It supplies the default `PasswordEncoder`, the documentation/Actuator `SecurityFilterChain`, the common exception handler, default `RestTemplate` builder, and the shared OpenAPI description. These are local framework defaults rather than external storage integrations; constructing the HTTP clients does not issue network requests. Each default bean backs off when the service provides its own implementation. Reactive applications do not load this Servlet baseline.

## Reactive HTTP client

`CommonReactiveClientAutoConfiguration` creates a default `WebClient` only when WebFlux and Reactor Netty are present. It backs off when the service provides its own client. `spring-boot-starter-webflux` is optional in common; gateway, mall-catalog and mall-trade declare it directly because they use `WebClient`.

## Storage capabilities

All storage switches default to `false`.

| Property | Capability | Notes |
| --- | --- | --- |
| `meta.common.storage.database.enabled` | DataSource, MyBatis-Plus and common `GlobalConfig` | Enables JDBC/DataSource and MyBatis-Plus auto-configuration. When false, the common import filter excludes JDBC/JPA and MyBatis-Plus auto-configurations, so a shared datasource URL in common configuration cannot create a connection pool. Database services explicitly enable this switch and declare MyBatis/PostgreSQL dependencies in their own POM. Services own `spring.datasource.*` overrides, including URL, username, password and pool settings. |
| `meta.common.storage.redis.enabled` | Redis cache and blacklist helpers | Enables the common Redis connection factory and templates unless the service provides replacements. |
| `meta.common.storage.elasticsearch.enabled` | Elasticsearch client and operations | Uses `elasticsearch.hosts`; a service can provide its own `ElasticsearchClient` or `ElasticsearchOperations`. |
| `meta.common.storage.rocketmq.enabled` | RocketMQ producer and consumer helpers | Registers helpers only. Producers and consumers are not started automatically. |
| `meta.common.storage.kafka.enabled` | Kafka integration and common domain-event publisher | Allows Spring Boot Kafka auto-configuration and the common Kafka-backed `DomainEventPublisher`. |
| `meta.common.storage.object.enabled` | Object storage | Selects `storage.type=local`, `minio` or `s3`. Provider-specific classes are loaded only for the selected provider. |

## Service discovery

Zookeeper discovery and the Dubbo registry are independently configured.

| Property | Default | Purpose |
| --- | --- | --- |
| `meta.common.discovery.zookeeper.enabled` | `false` | Enables Spring Cloud Zookeeper and discovery auto-configuration. Services using `@EnableDiscoveryClient` explicitly enable this; services that do not use discovery leave it disabled. |
| `meta.common.discovery.dubbo.registry-address` | `N/A` | Dubbo registry address. Services using `@DubboReference` or `@DubboService` set this to `zookeeper://${spring.cloud.zookeeper.connect-string}`. |

Services that only depend on common but do not use service discovery or Dubbo do not connect to Zookeeper. Reactive services that opt in receive the common fault-tolerant subclass as the single `ZookeeperReactiveDiscoveryClient` bean; it replaces Spring Cloud's default bean rather than adding a second client to the composite. Discovery errors are logged and returned as an empty result.

## Cross-cutting features

All feature switches default to `false`.

| Property | Capability |
| --- | --- |
| `meta.common.features.trace.enabled` | Trace filters, service and aspect |
| `meta.common.features.tenant.enabled` | Tenant context filter |
| `meta.common.features.audit.enabled` | Operation log service, aspect and controller; also requires `meta.common.storage.database.enabled=true` and scans the common audit mapper |
| `meta.common.features.metrics.enabled` | Performance metrics service, aspect and controller |
| `meta.common.features.alert.enabled` | Alert service, aspect and controller |
| `meta.common.features.encryption.enabled` | Field encryption service and aspect |
| `meta.common.features.scheduler.enabled` | Shared Quartz manager and Spring Boot Quartz scheduler |
| `meta.common.features.ai-test.enabled` | AI-assisted test service and controller |
| `meta.common.features.log-storage.enabled` | Logback RocksDB appender; off by default so ordinary service startup does not open a local RocksDB database |
| `meta.common.features.log-query.enabled` | RocksDB log query service and controller; also requires `log-storage.enabled=true` |
| `meta.common.features.rocksdb-manager.enabled` | Legacy business-log RocksDB manager and its scheduled cleanup; off by default |
| `meta.common.features.method-logging.enabled` | `@LogMethod` aspect; off by default and enabled by mall-trade because it uses the annotation |
| `meta.common.features.controller-logging.enabled` | Legacy controller invocation logging aspect; off by default |
| `meta.common.features.jwt.enabled` | Shared `UserJwtUtil` helper; off by default |
| `meta.common.features.page-config.enabled` | `PageConfigVO` pagination defaults; off by default |
| `meta.common.features.internal-token.enabled` | Shared internal HMAC token utility; off by default. Servlet enforcement additionally requires `internal-token.enabled=true`. |
| `meta.common.features.domain-event.no-op-enabled` | Explicit no-op domain event publisher for services intentionally running without Kafka; off by default |
| `meta.common.features.service-governance.enabled` | Resilience4j circuit-breaker, retry, rate-limiter and governance health components; off by default |

## Service configuration examples

Enable only the capabilities used by the service:

```yaml
meta:
  common:
    storage:
      database:
        enabled: true
      redis:
        enabled: true
    features:
      encryption:
        enabled: true
```

Database credentials remain service-owned:

```yaml
spring:
  datasource:
    url: ${DB_URL}
    username: ${DB_USERNAME}
    password: ${DB_PASSWORD}
```

Object storage uses one provider:

```yaml
meta:
  common:
    storage:
      object:
        enabled: true
storage:
  type: local
```

## Optional Maven dependencies

The following common dependencies are optional. A service must declare the relevant integration dependency directly in its own POM:

- Database: `mybatis-plus-spring-boot3-starter`, `postgresql`; optional `mybatis-plus-join-boot-starter` and `mybatis-plus-jsqlparser` for services that use them
- Redis: `spring-boot-starter-data-redis`, `commons-pool2`, `spring-boot-starter-cache`, `caffeine`
- Kafka: `spring-kafka`
- RocketMQ: `rocketmq-client`
- Elasticsearch: `elasticsearch-java` and `elasticsearch-rest-client`
- MinIO: `minio`
- S3: `software.amazon.awssdk:s3`
- Quartz: `spring-boot-starter-quartz`
- Zookeeper discovery: `spring-cloud-starter-zookeeper-discovery`
- Dubbo RPC: `dubbo-spring-boot-starter`, `dubbo-registry-zookeeper`
- Resilience4j: `resilience4j-spring-boot3`, `resilience4j-all`
- WebClient: `spring-boot-starter-webflux`
- SkyWalking trace: `apm-toolkit-trace`

`spring-boot-starter-test` and the redundant direct JUnit/Mockito dependencies are test-scoped in common and are not propagated to consuming services. JWT helpers are enabled only by services that use them; mall-user and gateway opt in. Pagination configuration is enabled only by mall-user. Internal token utilities are enabled only by gateway and factory; factory also enables the servlet enforcement filter. Trace requires `apm-toolkit-trace` and the Dubbo API; alert/metrics aspects and service governance require the Dubbo API. Enabling those features requires declaring their provider dependencies directly in the service POM. Service governance additionally requires both Resilience4j dependencies. The Resilience4j-specific exception advice is isolated behind a classpath-conditional auto-configuration so services without the optional library can still load the common web exception handler.

Default beans use missing-bean conditions where the integration supports replacement. After enabling the relevant capability, a service can provide its own DataSource, connection factory, template, client, publisher, storage service or scheduler integration without modifying common source.

A disabled switch prevents common auto-configuration and filters the corresponding Spring Boot auto-configuration. This includes JDBC/DataSource/JPA and MyBatis-Plus when database is disabled, as well as Redis/Kafka/Quartz/RocketMQ, so a transitive starter or common datasource URL cannot silently create an unused integration. Legacy `/config` URL blocking has been removed from common web defaults because it could also reject legitimate `/configuration` endpoints. Service governance is also disabled unless `meta.common.features.service-governance.enabled=true`; its tuning remains under `service-governance.*`.

