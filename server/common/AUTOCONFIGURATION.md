# Common Auto-Configuration

The `common` module provides reusable defaults. Adding it as a Maven dependency does not enable every integration. OpenAPI defaults are registered only when Swagger model classes are present. Servlet services declare `springdoc-openapi-starter-webmvc-ui` directly; the reactive gateway declares `springdoc-openapi-starter-webflux-ui`. The common module keeps the MVC starter optional so it does not add Spring MVC to the gateway.

## Local configuration initializer

`spring.factories` registers `LocalConfig`, which optionally loads `application-common-local.yml` from the classpath or process working directory. It is a legacy local override hook, not an auto-configuration Bean. Its property source is inserted below system properties/environment variables, so process-level secrets and deployment settings cannot be shadowed by this file; it remains above packaged config data for local overrides.

## Capability dependency graph

The service owns its dependency declarations, credentials and provider selection. Common contributes conditional defaults; it does not make an unused integration mandatory.

```mermaid
flowchart TD
    S[Microservice] --> C[common library]
    S --> D[Service-owned POM dependencies]
    S --> P[Service-owned application.yml]
    C --> A[AutoConfiguration imports]
    A --> W[Servlet web defaults]
    A --> F[Independent feature switches]
    A --> DB[Database defaults]
    A --> R[Redis defaults]
    A --> ES[Elasticsearch defaults]
    A --> MQ[RocketMQ producer / consumer]
    A --> K[Kafka domain events]
    A --> O[Object storage provider]
    D --> CP[Provider classes on classpath]
    P --> SW[Explicit capability switches]
    P --> CFG[Service credentials and connection settings]
    SW --> F
    SW --> DB
    SW --> R
    SW --> ES
    SW --> MQ
    SW --> K
    SW --> O
    CP --> DB
    CP --> R
    CP --> ES
    CP --> MQ
    CP --> K
    CP --> O
    F --> B[Conditional default beans]
    DB --> B
    R --> B
    ES --> B
    MQ --> B
    K --> B
    O --> B
    B --> OV[Service-provided beans take precedence]
```

The common auto-configuration import filter additionally gates Spring Boot Redis data/health, Kafka, Quartz and RocketMQ auto-configurations. Database auto-configuration is deliberately not filtered: a service that directly declares database dependencies retains control of its own DataSource and MyBatis setup.

## Initialization and external side-effect boundaries

| Capability | When beans/resources are created | External side effects |
| --- | --- | --- |
| Common Servlet web defaults | Servlet context startup | Registers security chain, exception advice, REST client defaults; does not contact an external service |
| Database defaults | Database switch and MyBatis classes available | Registers MyBatis defaults only; no database connection is opened by these defaults |
| Redis | Redis switch and provider classes available | Spring Boot creates the connection factory; connection/health activity can occur when clients or health indicators are used; the import filter suppresses Redis data and health auto-configuration when disabled |
| Elasticsearch | Elasticsearch switch plus ElasticsearchClient, RestClient and RestClientTransport classes available | Creates default client objects only when the REST transport classes are present; a custom ElasticsearchClient can be supplied without the default REST transport. Network requests occur when the client is used |
| RocketMQ producer | Parent and producer switches enabled | Client start is lazy on first send; shutdown only applies after startup |
| RocketMQ consumer | Parent and consumer switches enabled | No subscription until the service explicitly calls `start()` |
| Kafka domain events | Kafka switch and KafkaTemplate available | Broker interaction occurs when the publisher sends an event |
| Local object storage | Object storage enabled and local provider selected | Uses local filesystem paths; no MinIO/S3 client is created |
| MinIO / S3 | Object storage enabled, provider selected and provider classes available | Creates provider client objects; remote requests occur when storage operations execute |
| Quartz | Scheduler feature enabled | Spring Boot scheduler lifecycle starts; JDBC job store may use the service DataSource |
| Zookeeper discovery | Service explicitly enables discovery and declares its starter | Discovery client connects to the configured Zookeeper ensemble |
| Dubbo registry | Service declares Dubbo and configures a real registry address | Registry interaction occurs; the default `N/A` address avoids selecting Zookeeper |
| RocksDB log storage/query/manager | Corresponding feature switch and RocksDB runtime available | Native library and RocksDB database are initialized; enabling the manager also activates Spring `@Scheduled` processing application-wide, with RocksDB expiry cleanup scheduled daily at 03:00 |
| Trace / tenant / audit / metrics / alert / encryption | Each feature switch enabled and required classes available | Registers local filters/aspects/services; no broker or database client is started by these feature switches alone |
| AI test | AI-test switch and trace/metrics/alert dependencies available | AI integrations are invoked only when the service operation is used |

## Bean-level registration and side-effect matrix

The table lists the default bean types registered by each common auto-configuration. A service-provided bean of the same contract takes precedence where the configuration uses `@ConditionalOnMissingBean`.

| Auto-configuration | Default bean(s) | Registration condition | Creation-time and runtime side effects |
| --- | --- | --- | --- |
| `CommonWebAutoConfiguration` | `PasswordEncoder`, `RestTemplate`, `SecurityFilterChain`, `GlobalExceptionHandler` | Servlet application | Creates local security/web objects only. `RestTemplate` makes no request until a service invokes it. |
| `SwaggerAutoConfiguration` | `OpenAPI` | Swagger model classes present | Creates an in-memory OpenAPI model; no network access. |
| `CommonSecurityBeansAutoConfiguration` | `PageConfigVO` | Web application and `page-config.enabled=true` | In-memory pagination defaults only. |
| `JwtAutoConfiguration` | `UserJwtUtil` | `jwt.enabled=true` and JJWT classes present | Local token parsing/signing; no remote calls. |
| `DatabaseAutoConfiguration` | MyBatis-Plus `GlobalConfig` | `storage.database.enabled=true` and MyBatis-Plus core present | Registers mapping defaults only; does not create a DataSource or open a database connection. |
| `MybatisPlusDefaultsAutoConfiguration` | `ConfigurationCustomizer`, `MetaObjectHandler` | Database switch and MyBatis-Plus extension classes present | Registers local MyBatis defaults; SQL is executed only by service operations. |
| `MybatisPlusPaginationAutoConfiguration` | `MybatisPlusInterceptor` with pagination | Database switch and pagination/jsqlparser classes present | Creates a local interceptor; no database connection. |
| `AuditMapperScanAutoConfiguration` | Common operation-log mapper proxies | Database and audit switches, MyBatis classes, no service-owned repository | Registers mapper proxies; database access occurs only when audit operations execute. |
| `LegacyAuditMapperScanAutoConfiguration` | Legacy audit mapper proxies | Database and legacy-audit switches, MyBatis classes, no service-owned repository | Registers mapper proxies; database access occurs only when legacy audit operations execute. |
| `AuditFeatureAutoConfiguration` | `OperationLogService`, `OperationLogAspect`, `OperationLogController` | Database and audit switches, MyBatis classes, Servlet application | Registers local audit components; persistence occurs on audited requests. Request arguments are stored only when `@LogMethod(param = true)` explicitly opts in; the default is false. Failure records store exception types rather than raw exception messages. |
| `LegacyAuditFeatureAutoConfiguration` | `AuditLogService`, `AuditAspect`, `AuditController` | Database and legacy-audit switches, MyBatis classes, Servlet application | Registers legacy audit components; persistence occurs on audited requests. |
| `RedisCacheAutoConfiguration` and `RedisCacheConfig` | `RedisTemplate`, `CacheManager`, `TokenBlacklistService`; Spring Boot supplies `RedisConnectionFactory`. `DistributedCacheService` is registered only when the optional Caffeine classes are present | `storage.redis.enabled=true` and Redis classes present | Creates templates/cache objects and a connection factory. Redis commands and health checks can open connections; no common startup ping is performed. |
| `ElasticsearchAutoConfiguration` | Low-level `RestClient`, `ElasticsearchClient`, `ElasticsearchService` | `storage.elasticsearch.enabled=true` and Elasticsearch classes present | Creates client/transport resources; HTTP requests occur when the client or a health indicator is used. |
| `RocketMQAutoConfiguration` | `MQProducer`, `MQConsumer` | RocketMQ parent switch plus the corresponding producer/consumer child switch | Creates client objects only. Producer starts on first send; consumer subscribes/starts only when the service calls `start()`. Shutdown is called only for started clients. |
| `DomainEventAutoConfiguration` | Kafka-backed `DomainEventPublisher` | Kafka switch and a `KafkaTemplate` bean | Creates a publisher wrapper. Sending events contacts Kafka; Spring Boot Kafka admin initialization may perform broker metadata operations when Kafka auto-configuration is enabled. |
| `NoOpDomainEventConfiguration` | No-op `DomainEventPublisher` | `domain-event.no-op-enabled=true` and no other publisher | No external side effect; intentionally discards events. |
| `ObjectStorageAutoConfiguration` | `LocalStorageService` | Object-storage switch and local provider selected (or `storage.type` omitted) | Uses the configured local filesystem path on upload; no remote client is created. |
| `MinioStorageAutoConfiguration` | `MinioClient`, `MinioService`, `MinioStorageService` | Object-storage switch, `storage.type=minio`, MinIO classes, no custom `StorageService` | Builds a MinIO client without a startup bucket request; remote calls occur on upload/read/delete/stat operations. Access and secret keys are required only when common creates the default client; a service-provided MinioClient does not require them. |
| `S3StorageAutoConfiguration` | `S3Client`, `DefaultS3Service`, `S3StorageService` | Object-storage switch, `storage.type=s3`, AWS SDK classes, no custom `StorageService` | Builds an AWS client using the default credentials chain; remote requests occur on storage operations. `aws.region` is required only when common creates the default client; a service-provided S3Client does not require it. |
| `QuartzAutoConfiguration` | `QuartzManager`; Spring Boot supplies `Scheduler` | `features.scheduler.enabled=true` and Quartz classes present | Enables the scheduler lifecycle and its worker threads. A JDBC job store may access the service DataSource. |
| `InternalTokenAutoConfiguration` | `InternalTokenUtil` | `features.internal-token.enabled=true` | Creates local HMAC token utility; no external calls. |
| `InternalTokenServletFilterAutoConfiguration` | `FilterRegistrationBean<InternalTokenFilter>` | `internal-token.enabled=true`, internal-token bean available, Servlet application | Registers a request filter; token validation is local. |
| `PermissionAutoConfiguration` | `RequirePermissionAspect` | Servlet application | Registers a local authorization aspect. Annotated requests query the service-provided `PermissionChecker`; absence of a checker denies access with HTTP 403. |
| `ServiceGovernanceAutoConfiguration` | Circuit-breaker/retry configs and registries, governance health indicator, aspect and controller | `service-governance.enabled=true`, Resilience4j and Dubbo API classes present | Creates in-memory registries and local AOP/health components; no broker or registry connection is initiated by these beans. |
| `CommonFeatureAutoConfiguration` feature imports | Trace service/filter/aspect/controller; tenant filter; operation audit service/aspect/controller; metrics service/aspect/controller; alert service/aspect/controller; encryption service/aspect | Each corresponding feature switch plus its classpath/application-type conditions | Registers local filters/aspects/controllers. Trace requires SkyWalking and Dubbo API classes; metrics requires a `MeterRegistry`; alert requires Actuator health and Dubbo API classes. These beans do not themselves open database or broker connections. |
| `AiTestAutoConfiguration` | `AiTestService`, `AiTestController` | `ai-test.enabled=true`, Servlet application, trace/metrics/alert beans available | Registers the test endpoint and service; AI/external integrations are invoked only when the endpoint/service is used. |
| `RocksDBManagerAutoConfiguration` | `RocksDBManager` | `rocksdb-manager.enabled=true` and RocksDB native classes present | Loads the native library and opens local RocksDB resources when enabled; scheduled cleanup may run. No network connection. |
| `LogQueryAutoConfiguration` | `LogQueryService`, `LogQueryController` | `log-storage.enabled=true`, `log-query.enabled=true`, RocksDB classes and Servlet application | Reuses the active `LogRocksDBAppender` database handle when the RocksDB Logback appender is selected; otherwise opens the configured local database. No network connection. |
| `MethodLoggingAutoConfiguration` | `LogMethodAspect` | `method-logging.enabled=true` | Local method interception and logging only. Method parameters and return values are excluded by default and require explicit annotation opt-in. |
| `ControllerLoggingAutoConfiguration` | `LoggerAop` | `controller-logging.enabled=true` | Logs controller class, method, duration and exception type only; request arguments and return values are never logged. |
| `Resilience4jExceptionHandlerAutoConfiguration` | `Resilience4jExceptionHandler` | `meta.common.features.resilience4j-exception-handler.enabled=true`, Resilience4j rate-limiter classes and Servlet application | Registers local exception translation; no external connection. |

Service discovery is configured outside these common bean factories: enabling Zookeeper discovery creates a discovery client that connects to the configured ensemble, and configuring a real Dubbo registry address connects Dubbo to that registry. Those integrations must remain explicitly enabled only in services that use them.

## Storage capabilities

All storage switches default to `false`.

| Property | Capability | Notes |
| --- | --- | --- |
| `meta.common.storage.database.enabled` | Common MyBatis-Plus defaults | Enables only common-provided `ConfigurationCustomizer`, `MetaObjectHandler`, `GlobalConfig` and the default pagination interceptor when its optional classes are present. Each default backs off when a service provides its own bean. When false, common database defaults are not registered; Spring Boot JDBC/DataSource/JPA and MyBatis-Plus auto-configuration remain available to services that declare and configure those dependencies themselves. Each service owns its dependencies and `spring.datasource.*`, including URL, username, password and pool settings. Services with a fully custom DataSource/SqlSessionFactory, such as ClickHouse-only data-pipeline, can leave this switch disabled. |
| `meta.common.storage.redis.enabled` | Redis connection, templates, cache and blacklist helpers | Enables Spring Boot Redis auto-configuration and common templates/cache helpers. The connection factory is created by Spring Boot from `spring.data.redis.*`, including host, port, username, password, database, SSL, cluster/sentinel and pool settings. A service can override the connection factory, templates or cache manager. The common JSON serializer restricts polymorphic deserialization to project DTOs, MyBatis-Plus pagination and explicitly supported collection/value types rather than accepting arbitrary classes. A custom `CacheManager` bean of any name suppresses the common Redis default; the optional Caffeine manager is registered only alongside a RedisCacheManager. When false, both Redis data and Redis Actuator health auto-configurations are filtered out. |
| `meta.common.storage.elasticsearch.enabled` | Elasticsearch client and operations | Uses `elasticsearch.hosts`; common manages and closes the low-level `RestClient`, and a service can provide its own `RestClient`, `ElasticsearchClient` or `ElasticsearchOperations`. |
| `meta.common.storage.rocketmq.enabled` | RocketMQ integration parent switch | Enables RocketMQ common integration. Producer and consumer helpers still require their own child switches. |
| `meta.common.storage.rocketmq.producer.enabled` | RocketMQ producer helper | Registers the producer only; it starts lazily on the first send and closes at shutdown. |
| `meta.common.storage.rocketmq.consumer.enabled` | RocketMQ consumer helper | Registers the consumer only; the service must provide `rocketmq.client.namesrv` and explicitly call `start()` to subscribe and start it. |
| `meta.common.storage.kafka.enabled` | Kafka integration and common domain-event publisher | Allows Spring Boot Kafka auto-configuration and the common Kafka-backed `DomainEventPublisher`. |
| `meta.common.storage.object.enabled` | Object storage | Selects `storage.type=local`, `minio` or `s3`. Provider-specific classes are loaded only for the selected provider. |

`meta.common.storage.database.enabled` controls only common-provided MyBatis-Plus defaults. It does not disable Spring Boot JDBC, DataSource, JPA or MyBatis-Plus auto-configuration for a service that declares those dependencies itself. This preserves service-owned datasource setup while keeping common's default beans opt-in. When `storage.type=minio`, configure `minio.accessKey` and `minio.secretKey` explicitly (prefer environment placeholders such as `${MINIO_ACCESS_KEY}` and `${MINIO_SECRET_KEY}`). The common module does not fall back to the public `minioadmin` credentials. When `storage.type=s3`, `aws.region` is required and credentials use the AWS SDK default provider chain (environment variables, shared credentials/config files, or workload/instance roles). Set `AWS_SHARED_CREDENTIALS_FILE` when credentials are mounted at a non-standard path. Upload filenames are normalized consistently across local, MinIO and S3 providers: directory components from either slash style are removed, blank names use `upload`, and `.`/`..` basenames are rejected.

## Service discovery

Zookeeper discovery and the Dubbo registry are independently configured.

| Property | Default | Purpose |
| --- | --- | --- |
| `meta.common.discovery.zookeeper.enabled` | `false` | Enables Spring Cloud Zookeeper and discovery auto-configuration. Services using `@EnableDiscoveryClient` explicitly enable this; services that do not use discovery leave it disabled. |
| `meta.common.discovery.dubbo.registry-address` | `N/A` | Dubbo registry address. Services using `@DubboReference` or `@DubboService` set this to `zookeeper://${spring.cloud.zookeeper.connect-string}`. |

Services that only depend on common but do not use service discovery or Dubbo do not connect to Zookeeper.

## Cross-cutting features

All feature switches default to `false`.

| Property | Capability |
| --- | --- |
| `meta.common.features.trace.enabled` | Trace filters, service and aspect |
| `meta.common.features.tenant.enabled` | Servlet tenant context filter that reads trusted gateway `X-Tenant-Id` into `TenantContext`; tenant-scoped MyBatis operations require a positive tenant ID and fail closed when it is absent; services using MyBatis tenant isolation must provide a `MultiTenantMybatisConfig` subclass with an explicit tenant-table allowlist |
| `meta.common.features.audit.enabled` | Operation log service, aspect and controller |
| `meta.common.features.metrics.enabled` | Performance metrics service, aspect and controller |
| `meta.common.features.alert.enabled` | Alert service, aspect and controller |
| `meta.common.features.encryption.enabled` | Field encryption service and aspect |
| `meta.common.features.scheduler.enabled` | Shared Quartz manager and Spring Boot Quartz scheduler |
| `meta.common.features.ai-test.enabled` | AI-assisted test service and controller; requires trace, metrics and alert services to be enabled and available |
| `meta.common.features.log-storage.enabled` | Optional Logback RocksDB appender; the default Logback config is console-only, and the RocksDB-specific config must be selected explicitly |
| `meta.common.features.log-query.enabled` | RocksDB log query service and controller; also requires `log-storage.enabled=true` |
| `meta.common.features.rocksdb-manager.enabled` | Legacy business-log RocksDB manager and its scheduled cleanup; registered through opt-in auto-configuration and off by default |
| `meta.common.features.method-logging.enabled` | `@LogMethod` aspect; off by default and enabled by mall-trade because it uses the annotation |
| `meta.common.features.controller-logging.enabled` | Legacy controller invocation logging aspect; off by default |
| `meta.common.features.jwt.enabled` | Shared `UserJwtUtil` helper; off by default and only registered when optional JJWT classes are present |
| `meta.common.features.page-config.enabled` | `PageConfigVO` pagination defaults; off by default |
| `meta.common.features.internal-token.enabled` | Shared internal HMAC token utility; off by default. Servlet enforcement additionally requires `internal-token.enabled=true`. |
| `meta.common.features.domain-event.no-op-enabled` | Explicit no-op domain event publisher for services intentionally running without Kafka; off by default |
| `meta.common.features.service-governance.enabled` | Common governance for `@DubboService` RPC methods (common aspect, registries, health indicator and controller); off by default. Resilience4j annotation aspects are separately activated by a service's own starter dependency |
| `meta.common.features.resilience4j-exception-handler.enabled` | Resilience4j `RequestNotPermitted` exception translation; off by default and enabled only by services using the annotation-based rate limiter |

## Web and security defaults

Servlet applications receive the common web defaults when the required Spring classes are present: the shared security configuration, a replaceable BCrypt `PasswordEncoder`, `RestTemplate` support and the common exception handler. These are not feature switches; a service can replace the corresponding beans. Reactive applications do not receive these Servlet components.

JWT signing uses `JWT_SECRET`. The development profile alone provides a clearly marked development fallback; production does not. Production deployments must supply a unique secret of at least 64 characters for HS512 through the environment. The server Compose stack requires the same `JWT_SECRET` for gateway and mall-user.

The gateway strips client-supplied `X-User-Id`, `X-User-Name`, `X-User-Role`, `X-Tenant-Id`, `X-Internal-Token` and `X-Original-Token` before authentication, then writes trusted identity values from validated JWT claims. GraphQL subgraph calls forward only this trusted allowlist and generate a fresh internal token. Direct service access must remain network-restricted until that service enables the internal-token filter; identity headers alone are not proof of gateway origin.

Field encryption is opt-in and requires explicit `security.encryption.password` and `security.encryption.salt` values. The password must be at least 32 UTF-8 bytes and the salt at least 16 UTF-8 bytes. Keep both stable: existing AES/ECB ciphertext can only be decrypted with the exact password and salt originally used. Generic and non-searchable fields use versioned AES-GCM ciphertext (`gcm:v1:`) with legacy AES/ECB read compatibility. Searchable email/telephone fields still use deterministic legacy AES/ECB for existing mapper lookups. `EncryptionService` stores new email/telephone values using versioned AES-GCM (`gcm:v1:`) and exposes domain-separated HMAC-SHA256 blind indexes with normalized email/phone input. The mall-user SQL schema defines `email_lookup_hash` and `phone_lookup_hash`; `UserDO` maps those columns and login, phone lookup, and admin email filtering query the blind indexes while retaining legacy plaintext/deterministic AES lookup fallback. `security.encryption.blind-index-backfill.enabled=true` opts into a paginated startup backfill that decrypts legacy values, rewrites them as AES-GCM, and writes their blind indexes; leave it disabled until the schema is initialized and the configured encryption key matches the legacy data. In mall-user, `UserDO.email`/`telephone` and `UserDTO.email` use the field-encryption aspect. The aspect decrypts direct entities, `IPage` records and `ApiResponse.data`. Legacy email and phone formats are recognized before strict ciphertext decryption, so malformed ciphertext fails closed rather than being returned as plaintext.

The internal token secret is not supplied by common defaults or Compose fallbacks. Set `INTERNAL_TOKEN_SECRET` explicitly in the gateway and every downstream service that validates the token. It must contain at least 32 UTF-8 bytes. Direct application startup without the variable generates a random per-boot secret and logs a warning, which fails closed but will not interoperate across services.

`@RequirePermission` is enforced in every Servlet service by the common permission aspect. Each service that uses the annotation must provide a `PermissionChecker`. If no checker exists, annotated requests fail closed with HTTP 403; they are not silently allowed. Checkers are provided by mall-user, factory, finance, blockchain, scm-inventory and scm-logistics. Finance and both SCM services currently grant their declared service permissions to the trusted `ADMIN` role only; non-admin role grants remain denied until those services define scoped business-role policies. Blockchain grants `USER` only the four self-wallet operations (create/read/deposit/withdraw) and grants `ADMIN` the declared wallet permissions. Wallet ownership IDs are taken from the gateway-authenticated `X-User-Id` header, not request parameters or payloads; deposit/withdraw domain operations verify ownership.

## Auto-configuration inventory

| Auto-configuration | Activation boundary | Responsibility |
| --- | --- | --- |
| `CommonWebAutoConfiguration` | Servlet application | Shared security, exception handling, replaceable password encoder and REST client defaults |
| `SwaggerAutoConfiguration` | Swagger classes on classpath | Shared OpenAPI model defaults; MVC/WebFlux UI starter is declared by each service |
| `CommonSecurityBeansAutoConfiguration` | Web application and `features.page-config.enabled=true` | Replaceable `PageConfigVO` pagination defaults |
| `JwtAutoConfiguration` | `features.jwt.enabled=true` and JJWT classes available | JWT helper |
| `DatabaseAutoConfiguration` | `storage.database.enabled=true` and MyBatis-Plus core available | Replaceable MyBatis-Plus `GlobalConfig` |
| `MybatisPlusDefaultsAutoConfiguration` | Database switch and MyBatis-Plus extension available | Replaceable configuration customizer and meta-object handler |
| `MybatisPlusPaginationAutoConfiguration` | Database switch and pagination classes available | Optional pagination interceptor |
| `RedisCacheAutoConfiguration` | `storage.redis.enabled=true` and Redis classes available | Replaceable Redis templates, cache manager and blacklist/cache helpers |
| `CaffeineCacheAutoConfiguration` | Redis switch, RedisTemplate, RedisCacheManager, Caffeine and Spring cache classes available | Optional local Caffeine cache manager; absence of Caffeine does not prevent Redis integration |
| `ElasticsearchAutoConfiguration` | `storage.elasticsearch.enabled=true` and Elasticsearch classes available | Elasticsearch clients and operations |
| `RocketMQAutoConfiguration` | RocketMQ parent and producer/consumer child switches | Lazy producer and explicitly started consumer |
| `ObjectStorageAutoConfiguration` | `storage.object.enabled=true` | Provider selection and shared storage contract |
| `MinioStorageAutoConfiguration` | Object storage enabled, MinIO selected and MinIO classes available | MinIO provider |
| `S3StorageAutoConfiguration` | Object storage enabled, S3 selected and AWS SDK classes available | AWS S3 provider |
| `DomainEventAutoConfiguration` | Kafka storage enabled and Kafka template available | Kafka-backed domain event publisher |
| `NoOpDomainEventConfiguration` | `features.domain-event.no-op-enabled=true` | Explicit no-op publisher |
| `InternalTokenAutoConfiguration` | `features.internal-token.enabled=true` | Internal HMAC token helper |
| `InternalTokenServletFilterAutoConfiguration` | Internal-token switch and Servlet application | Internal request token filter |
| `PermissionAutoConfiguration` | Servlet application | Enforces `@RequirePermission`; missing checker denies access |
| `QuartzAutoConfiguration` | `features.scheduler.enabled=true` | Shared Quartz manager |
| `ServiceGovernanceAutoConfiguration` | `features.service-governance.enabled=true` and Resilience4j classes | Circuit-breaker, retry, rate-limit and governance endpoints |
| `AuditMapperScanAutoConfiguration` | Database and audit switches, MyBatis classes and no service-owned repository | Mapper scan for common operation logs |
| `LegacyAuditMapperScanAutoConfiguration` | Database and legacy-audit switches, MyBatis classes and no service-owned repository | Mapper scan for legacy audit records |
| `LegacyAuditFeatureAutoConfiguration` | Database and legacy-audit switches, MyBatis classes and Servlet application | Legacy audit service, aspect and controller |
| `CommonFeatureAutoConfiguration` | Individual feature switches | Trace, tenant, audit, metrics, alert and encryption |
| `AiTestAutoConfiguration` | AI-test switch plus the trace service | AI-assisted test service and controller |
| `RocksDBManagerAutoConfiguration` | RocksDB manager switch and RocksDB classes | Legacy RocksDB manager |
| `LogQueryAutoConfiguration` | Log-query and log-storage switches plus RocksDB classes | RocksDB log query service |
| `MethodLoggingAutoConfiguration` | Method-logging switch | `@LogMethod` aspect |
| `ControllerLoggingAutoConfiguration` | Controller-logging switch | Legacy controller logging aspect |
| `Resilience4jExceptionHandlerAutoConfiguration` | Resilience4j classes and Servlet application | Resilience4j-specific exception advice |

The import filter in `META-INF/spring.factories` additionally gates Spring Boot Redis data/health, Kafka, Quartz and RocketMQ auto-configurations. It does not filter JDBC/DataSource/JPA or MyBatis-Plus auto-configurations: those remain available to services that explicitly declare the corresponding dependencies. Common's own database defaults are gated separately by `storage.database.enabled`.

## Profile and deployment boundaries

| Deployment configuration | Services | Spring Cloud Zookeeper discovery root | Dubbo registry group | Data stores |
| --- | --- | --- | --- | --- |
| `docker-compose.server.yml` | All services in the server stack | Default dev namespace | `/dev/metawebthree/dubbo` | Development LAN PostgreSQL/Redis settings from `application-common-dev.yml` |
| `docker-compose.digital-twin.yml` overlay | `gateway`, `factory-service`, `mall-user-service` | `/prod/metawebthree` | `/prod/metawebthree/dubbo` | Compose PostgreSQL/Redis with required credentials |

The digital-twin overlay changes only the three services that form its authenticated gateway/user/factory path. Other services retain the server stack dev profile and are not silently moved to the production registry or data stores. Production Zookeeper discovery and Dubbo registry namespaces are kept aligned so dev consumers cannot accidentally discover production providers through the same registry group.

## Service component-scan boundary

The 14 service application classes were statically reviewed. Their component-scan roots are service-owned packages; none scans `com.metawebthree.common` or uses a broad common-package `@ComponentScan`. Common beans are loaded through `AutoConfiguration.imports`; `spring.factories` is limited to `LocalConfig` and `CommonOptionalAutoConfigurationImportFilter`. This prevents common stereotype classes from bypassing their auto-configuration import conditions through service component scanning.

## Service capability enablement matrix

The table records the explicit switches currently declared in each service's main `application.yml`. It is a configuration inventory, not a substitute for checking every injection point or profile-specific override.

| Service | Zookeeper | Dubbo registry | Database defaults | Redis | Elasticsearch | RocketMQ | Kafka | Object storage | Internal-token utility | Servlet filter | Other inbound verification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gateway | on | on | — | on | — | — | — | — | on | — | Validates user JWT and signs downstream requests |
| data-pipeline | on | — | off | — | — | — | on | — | on | on | REST analytics/lineage/OLAP APIs are ADMIN-only; dashboard WebSocket also validates HMAC token and ADMIN identity |
| ai-service | on | on | on | — | — | — | on | — | on | on | Authenticated AI API requests require gateway token |
| finance-service | on | — | on | — | — | — | on | — | on | on | Finance and reporting APIs require gateway authentication |
| mall-user-service | on | on | on | on | — | — | — | — | on | on | Public login/registration paths remain JWT-exempt at gateway; all requests still carry HMAC token |
| factory-service | on | on | on | — | — | — | on | — | on | on | Servlet requests require gateway token |
| mall-trade-service | on | on | on | — | — | — | on | — | on | on | Alipay and exchange payment callbacks are JWT/RBAC-exempt at gateway; downstream still requires HMAC token and verifies provider signatures |
| mall-social-service | on | on | on | — | — | — | — | — | on | on | Live room and group-buying APIs require gateway authentication |
| platform-service | on | on | on | on | — | producer | — | on | on | on | Servlet requests require gateway token |
| mall-catalog-service | on | on | on | — | on | producer | on | — | on | on | Product, recommendation and GraphQL APIs require gateway authentication |
| erp-management-service | on | on | on | — | — | — | — | — | on | on | CRM, HRM and project APIs require gateway authentication |
| blockchain-service | on | — | on | — | — | — | — | — | on | on | Wallet and traceability APIs require gateway authentication |
| scm-inventory-service | on | on | on | — | — | — | on | — | on | on | Servlet requests require gateway token |
| scm-logistics-service | on | on | on | — | — | — | on | — | on | on | Procurement, logistics and RMA APIs require gateway authentication |

`—` means no explicit opt-in is present in the main service configuration. The current profile-specific `application-*.yml` files were also checked; no additional common feature switches override this inventory. Environment variables may still override deployment values. RocketMQ producer/consumer child switches are shown separately from the parent integration switch.

The internal-token utility and the Servlet enforcement filter are separate opt-ins. The gateway needs the utility to sign downstream calls but is Reactive and must not register the Servlet filter. All 13 Servlet services, including Data Pipeline, enforce the HMAC token on every request path except the filter's explicit health, error and API-documentation exclusions. Data Pipeline additionally validates its dashboard WebSocket handshake and restricts its REST analytics, lineage and OLAP APIs to ADMIN at the gateway. Public login/registration and payment callback routes remain exposed only through the gateway: the gateway skips user JWT/RBAC where required but still strips client-supplied internal-token headers and signs a fresh HMAC token. Third-party payment callbacks additionally verify their provider signatures in the downstream service.

## Cross-cutting feature enablement matrix

This matrix records the current explicit feature opt-ins and the services that consume them. Features without an enabled service remain available as opt-in capabilities; do not enable them globally just because the dependency is present.

| Common feature | Enabled services | Confirmed service-side use |
| --- | --- | --- |
| `jwt` | gateway, mall-user-service | Gateway authentication and mall-user token validation/session operations |
| `page-config` | mall-user-service | `PageConfigVO` pagination defaults |
| `encryption` | mall-user-service | `EncryptionService` for user email/telephone persistence and response handling |
| `tenant` | mall-trade-service, mall-catalog-service | `TenantContextFilter` and service-owned MyBatis tenant handlers |
| `scheduler` | mall-trade-service | `QuartzManager` for settlement and reconciliation jobs; job registration is separately gated by `payment.quartz.enabled` |
| `method-logging` | mall-trade-service | `@LogMethod` on settlement, exchange, reconciliation, risk and wallet application services |
| `resilience4j-exception-handler` | mall-catalog-service, platform-service | Shared exception translation for service-owned Resilience4j rate-limit annotations |
| `internal-token` | all 14 services | HMAC utility; the Servlet filter is separately enabled in all 13 Servlet services |
| `trace`, `audit`, `metrics`, `alert`, `ai-test`, `legacy-audit`, `log-storage`, `log-query`, `rocksdb-manager`, `controller-logging`, `service-governance`, `domain-event.no-op` | none currently | No service-level opt-in or confirmed service consumer found in the current source/configuration scan |

The feature-use scan also confirmed that the optional common features above are not implicitly required by unrelated services. The storage capability matrix remains separate because storage integrations are controlled by `meta.common.storage.*` rather than `meta.common.features.*`.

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

## Required common dependencies

These dependencies are compile/runtime requirements of common itself, not optional service integrations:

| Dependency | Reason |
| --- | --- |
| `spring-boot-starter-aop` | Common permission, audit, trace, metrics, encryption and logging aspects |
| `spring-boot-starter-actuator` | Health endpoint integration, metrics and health-aware common features |
| `spring-security-core`, `spring-security-web`, `spring-security-config` | Shared Servlet security defaults and password/security abstractions |
| `grpc-protobuf`, `grpc-stub`, `protobuf-java` | Generated gRPC message and Stub APIs are part of common's shared public API |
| `commons-io` | Common file storage and key-file utilities |
| `jackson-databind` | Common Redis/Kafka/RocksDB serialization and JSON handling |

`spring-boot-starter-web` remains optional: only Servlet services declare it. Test dependencies are test-scoped and do not propagate to consumers. Optional integrations below are not required to compile or use the common baseline.

## Optional Maven dependencies

The following common dependencies are optional. A service must declare the relevant integration dependency directly in its own POM:

- Lombok: `org.projectlombok:lombok` is compile-time only; services using Lombok annotations declare it directly with `provided` scope
- Bean Validation: not declared by common; services using `jakarta.validation` annotations declare `spring-boot-starter-validation` directly
- gRPC API: common keeps `grpc-protobuf`, `grpc-stub` and `protobuf-java` as required dependencies because generated RPC message/stub classes are part of the shared API; `grpc-netty` transport is not included
- Database: `mybatis-plus-spring-boot3-starter` and `mybatis-plus-jsqlparser` for common defaults; services declare `postgresql` for PostgreSQL and `mybatis-plus-join-boot-starter` when using `MPJBaseMapper`
- RocksDB: `org.rocksdb:rocksdbjni`; required only for services enabling `log-storage`, `log-query` or `rocksdb-manager`
- JWT: `jjwt-api`, `jjwt-impl`, `jjwt-jackson`; only gateway and mall-user enable JWT
- OpenAPI UI: `springdoc-openapi-starter-webmvc-ui` is optional in common; Servlet services declare it directly, while gateway declares `springdoc-openapi-starter-webflux-ui`
- Redis: `spring-boot-starter-data-redis`; optional local Caffeine fallback: `spring-boot-starter-cache` plus `caffeine`. Services that configure Lettuce pooling declare `commons-pool2` directly.
- Kafka: `spring-kafka`
- RocketMQ: `rocketmq-client`
- Elasticsearch: `elasticsearch-java` and `elasticsearch-rest-client`
- MinIO: `minio`
- S3: `software.amazon.awssdk:s3`
- Quartz: `spring-boot-starter-quartz`

- Dubbo RPC: `dubbo-spring-boot-starter`; services using Zookeeper registry declare `dubbo-registry-zookeeper` directly
- Resilience4j: `resilience4j-spring-boot3`, `resilience4j-all`
- SkyWalking trace: `apm-toolkit-trace`


GraphQL/Federation, PostgreSQL driver, MyBatis-Plus Join, Zookeeper discovery, Commons Pool and gRPC Netty transport are not common dependencies because common source does not use them; services declare only the ones they actually use.

`spring-boot-starter-webflux` is not included by common. Only the gateway declares it directly for WebClient-based OpenAPI aggregation; mall-catalog and mall-trade do not use WebClient or reactive APIs. `spring-boot-starter-test` and the redundant direct JUnit/Mockito dependencies are test-scoped in common and are not propagated to consuming services. JWT helpers are enabled only by services that use them; mall-user and gateway opt in. Pagination configuration is enabled only by mall-user. The internal-token utility is enabled in all 14 backend services. Servlet enforcement is enabled in all 13 Servlet services; the Reactive gateway uses the utility only to sign downstream requests and does not register the Servlet filter. Data Pipeline uses both the common Servlet filter for REST requests and its dedicated WebSocket handshake validation. Trace requires `apm-toolkit-trace` and the Dubbo API; alert/metrics aspects and service governance require the Dubbo API. Enabling those features requires declaring their provider dependencies directly in the service POM. Service governance additionally requires both Resilience4j dependencies. The Resilience4j-specific exception advice is isolated behind a classpath-conditional auto-configuration so services without the optional library can still load the common web exception handler.

Common's default HTTP client configuration supplies `RestTemplate`; it no longer creates a `WebClient` for every Servlet service. `spring-boot-starter-web` is optional in common: Servlet services declare it directly in their own POM, while the Reactive gateway declares only WebFlux and does not inherit Spring MVC from common. The gateway provides the `WebClient.Builder` used by OpenAPI aggregation and declares WebFlux directly. Default beans use missing-bean conditions where the integration supports replacement. A service can provide its own DataSource, connection factory, template, client, publisher, storage service or scheduler integration without modifying common source.

A disabled switch prevents the corresponding common auto-configuration. The import filter additionally gates Spring Boot Redis data/health, Kafka, Quartz and RocketMQ auto-configurations so unused starters cannot silently create those integrations. JDBC/DataSource/JPA/MyBatis auto-configuration is intentionally not filtered by the common database switch; services that declare and configure those dependencies retain control of their own database setup. Legacy `/config` URL blocking has been removed from common web defaults because it could also reject legitimate `/configuration` endpoints. Common Dubbo service governance is disabled unless `meta.common.features.service-governance.enabled=true`; its tuning remains under `service-governance.*`. This switch does not gate Resilience4j's own `@CircuitBreaker`/`@RateLimiter` annotation aspects when a service explicitly declares `resilience4j-spring-boot3`. The current annotation users are `mall-catalog-service` and `platform-service`; both declare the starter directly, while common keeps the starter optional.

