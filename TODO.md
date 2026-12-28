# TODO

## 永久性规范（持续约束）
- [后端代码规范](CODE_PINCEPLES/CODE_PRICEPLES)
- [前端代码规范](CODE_PINCEPLES/FRONTEND_PRICEPLES)
- [区块链合约规范](CODE_PINCEPLES/BLOCK_CHAIN_CONTRACT_PRICEPLES)

> 审计记录（2026-11-27）：按 CHECK_LIST.md 对原 19 个 `[x]` 项逐项核查。
> 通过核心验收的 5 项（原 11、14、15、16、17）已从本文件删除，其遗留改进转入第 5 节；
> 其余 14 项未通过，已改回 `[ ]` 并在每项后附问题与建议修改方式。

## 可执行任务

### 1. 需人工决策

- [ ] 重构 common 模块为显式 opt-in 的可复用自动配置，确保引用 common 不会自动启用未使用的能力。
  - 目标约束：
    - common 负责提供统一依赖、默认实现和可覆盖的配置，不替具体微服务决定启用哪些能力。
    - 每个能力必须由微服务通过独立配置显式启用；未启用时不创建对应 Bean、不初始化外部客户端、不尝试连接外部服务。
    - 默认实现必须使用 `@ConditionalOnMissingBean` 等条件允许微服务替换实现；配置属性遵循 Spring Boot 标准覆盖规则，数据库等连接凭据由服务自身配置。
    - 兼容 Servlet 与 Reactive 服务，不因自动配置扫描导致错误注册 Web 组件。
  - [x] 1. 建立 common 自动配置清单与依赖关系图。
    - 已完成首轮盘点：自动配置入口、数据库/Redis/ES/RocketMQ/Kafka/对象存储/Quartz，以及 trace/tenant/audit/metrics/alert/encryption；发现 Redis、Kafka、Quartz 的 Spring Boot classpath 自动配置会绕过 common 自身开关，已增加统一导入过滤器。
    - 修正数据库开关边界：原导入过滤器会在 `meta.common.storage.database.enabled=false` 时一并屏蔽 Spring Boot JDBC/DataSource/JPA 和 MyBatis-Plus 自动配置，导致服务自有依赖与 `spring.datasource.*` 被 common 开关误伤。现数据库开关仅控制 common 自己的 MyBatis 默认 Bean；服务自有数据库依赖及自动配置保持可用，并调整过滤器测试验证该行为。
    - 收敛 OpenAPI 依赖边界：`springdoc-openapi-starter-webmvc-ui` 原先由 common 非 optional 传递给所有服务。现 common 将 MVC starter 改为 optional，将 Swagger `OpenAPI` Bean 拆到 classpath 条件自动配置；13 个 Servlet 服务显式声明 MVC UI starter，gateway 保留原有的 common MVC starter exclusion 并只声明 WebFlux UI starter，避免 common 隐式决定服务的 Web 技术栈；增加缺少 Swagger 类时跳过配置的测试。
    - 已完成 Zookeeper/Dubbo 首轮迁移：common 默认关闭 Spring Cloud Zookeeper discovery、Dubbo registry 默认 `N/A`；13 个 `@EnableDiscoveryClient` 服务显式启用 Zookeeper，已识别的 Dubbo provider/consumer 显式设置 registry address；已删除原 `FaultTolerantZookeeperDiscoveryConfig`/Client：它实际注册为第二个 `ReactiveDiscoveryClient`，不会替换 composite 中的原始 Zookeeper client，可能导致重复发现和错误仍然传播。遗留：如需容错，必须设计能真正替换/装饰原始 client 的实现并添加集成测试。
    - 已补齐 legacy audit 与 RocksDB：旧 `com.meta.common.audit` Service/Aspect/Controller 受独立 `legacy-audit` 开关控制；Logback RocksDB appender 默认不打开数据库；`LogQueryService` 通过独立自动配置注册且同时要求 log-storage 与 log-query 开启；独立 `RocksDBManager` 的定时清理默认关闭。
    - 本轮补充扫描发现并修复：`DatabaseConfig` 无条件注册 `GlobalConfig`，绕过数据库开关；删除该旧配置。移除重复的 `PasswordConfig`，统一由 `CommonWebAutoConfiguration` 提供可覆盖的 `PasswordEncoder`。
    - 安全配置复查发现 `application-common.yml` 与两个 Compose 文件仍提供公开的 `mwt-internal-secret-2024` fallback，覆盖 `InternalTokenAutoConfiguration` 的随机密钥 fail-closed 逻辑；已移除公共默认值，Compose 改为强制要求 `INTERNAL_TOKEN_SECRET`，并确保 gateway/factory 都收到同一值。 `InternalTokenUtil` 构造时校验至少 32 UTF-8 bytes，避免配置弱 HMAC key。另删除 `application-common-prod.yml` 中硬编码 `minioadmin/minioadmin`，MinIO 凭据由启用 provider 的服务显式配置。 JWT 也存在相同的生产默认密钥问题；已将开发 fallback 移至 `application-common-dev.yml`，生产公共配置不再提供默认 secret，`JwtUtil` 改为要求 `jwt.secret`，生产由 `JWT_SECRET` 注入。
    - EncryptionService 原先使用源码内置的固定 password/salt，且 mall-user 默认启用字段加密；现改为必须显式配置 `security.encryption.password`/`salt`，Compose 和 `.env.example` 增加对应变量，校验 password 至少 32 UTF-8 bytes、salt 至少 16 bytes。为避免破坏已存储的 AES/ECB ciphertext，当前算法暂不变；后续 AES-GCM 需先制定版本化 ciphertext 与旧数据迁移方案。EncryptionAspect 失败日志不再输出实体对象，避免泄露明文 PII。 已补齐 mall-user 字段加密链路：`UserServiceImpl` 的两条用户创建路径、`UserAdminController` 邮箱/电话更新均在写入前加密；邮箱登录、电话登录/密码重置、管理端列表过滤均使用加密值查询，并兼容既有明文记录；`UserDTO.email` 标记为加密字段，`EncryptionAspect` 递归处理 `IPage` 记录及 `ApiResponse.data`，确保用户列表和管理端包装响应解密。`EncryptionService` 新增幂等加密与旧明文/旧 AES ciphertext 识别：合法 AES block ciphertext 仍严格解密，非 ciphertext 的旧明文保持原样，避免升级后旧账号无法登录。管理端关键词搜索对新加密邮箱采用完整邮箱精确匹配，昵称/用户名继续支持模糊匹配，旧明文邮箱保留模糊匹配。 已删除未使用且绕过该加密链路的旧 UserMapper XML 查询/更新入口；验证码和手机号不再写入日志；Dubbo `getUserPhone` 与 `listUsers` 响应在出站前解密手机号，避免将数据库 ciphertext 泄漏给调用服务。 加密/解密异常不再吞掉并继续执行：加密失败阻止持久化明文，解密失败阻止返回未解密数据。
 `JwtUtil` 启动时校验 HS512 key 至少 64 UTF-8 bytes，签名和校验统一使用 UTF-8，避免短密钥延迟到请求时才失败。 继续审计宽组件扫描路径时发现 `LogQueryController` 虽由自动配置方法提供 missing-bean 回退，但类自身缺少该条件；已补充 class-level `@ConditionalOnMissingBean`，防止服务自定义控制器时被扫描出默认实现。
    - 删除旧 `WebConfig`/`SecurityInterceptor`：它们会全局拦截 URL 中包含 `/config` 的请求，误伤 `/configuration` 等合法业务路由。
    - `JwtUtil`、`UserJwtUtil`、`PageConfigVO` 已由安全自动配置显式导入，移除其 stereotype，避免宽扫描重复注册；未使用的 `ProjectAuthorVO` 移除 stereotype。
    - `LoggerAop` 与 `LogMethodAspect` 改由独立自动配置和默认关闭开关注册；mall-trade 因使用 `@LogMethod` 显式启用 `method-logging`。
    - `RocksDBManager` 将 RocksDB native library 加载从静态初始化移至启用后的 `init()`，避免仅加载类时触发 native 初始化。
    - 修复 `common/pom.xml` 中 8 处把字面量 `\\n` 写入 XML 的格式错误，恢复为合法换行。
    - 本轮扫描又发现 `ServiceGovernanceAutoConfiguration` 使用 `matchIfMissing=true`，会在所有引用 common 的服务默认创建 Resilience4j Registry、Aspect、HealthIndicator 和治理 Controller；现已改为 `meta.common.features.service-governance.enabled=true` 才启用，并限制治理 Controller 只在 Servlet 服务注册；补充 Controller 自身的 classpath/property 条件，防止宽组件扫描绕过 feature 开关，并增加宽扫描默认关闭测试。
    - JWT helper、PageConfigVO 和 InternalTokenUtil 也改为独立 opt-in：gateway/mall-user 显式启用 JWT；gateway 同时启用 Redis blacklist 并在 POM 显式声明 Redis/cache/pool 依赖，mall-user 启用 page-config，gateway/factory 启用 internal-token；factory 的 servlet filter 还要求 `internal-token.enabled=true`。
    - 新增服务治理默认关闭/显式开启测试；新增 optional provider classpath guard；JWT/PageConfig/InternalToken 默认关闭及服务启用测试。
    - NoOpDomainEventConfiguration 原先默认注册空操作 Publisher，可能掩盖 Kafka 未启用；现改为 `meta.common.features.domain-event.no-op-enabled=true` 才注册，并增加默认关闭/显式启用/自定义覆盖测试。
    - common 的 `GlobalExceptionHandler` 原先直接引用 optional 的 `RequestNotPermitted`，导致没有 Resilience4j 的服务可能在加载 common web 默认配置时缺类；现拆分为 classpath-conditional `Resilience4jExceptionHandlerAutoConfiguration`。
    - 已补充 `AuditMapperScanAutoConfiguration`、`LegacyAuditMapperScan/FeatureAutoConfiguration`、`AiTestAutoConfiguration` 和 `RocksDBManagerAutoConfiguration` 到 `AutoConfiguration.imports`，并增加注册清单测试，防止后续分支更新意外丢失自动配置入口。
    - 已新增并维护 `server/common/AUTOCONFIGURATION.md`，列出 AutoConfiguration 入口、激活条件、职责、服务级配置方式和可选 Maven 依赖；补充 Servlet 安全默认行为、`@RequirePermission` fail-closed 约束，并纠正 database 开关不会屏蔽服务自有 JDBC/JPA/MyBatis-Plus 自动配置的文档错误。自动配置清单已覆盖 imports 中的 mapper scan、legacy audit、内部 token、权限和异常处理入口；`AUTOCONFIGURATION.md` 已补充能力级依赖关系图、能力级初始化副作用表和逐 Bean 注册条件/默认 Bean/创建副作用矩阵。各服务实际启用清单单独维护在任务 7，Maven/上下文验证仍在任务 9。
    - 已补充 common 能力依赖关系 Mermaid 图、数据库/Redis/ES/RocketMQ/Kafka/对象存储/Quartz/Zookeeper/Dubbo/RocksDB/横切能力副作用表，以及覆盖全部 `AutoConfiguration.imports` 入口的逐 Bean 注册条件、默认 Bean 和副作用矩阵。
    - `spring.factories` 仍注册 `LocalConfig` ApplicationContextInitializer，用于读取可选 `application-common-local.yml`；已调整优先级为低于系统属性/环境变量、高于打包配置，避免本地文件覆盖部署密钥和进程级设置，并在文档说明其行为。
    - 盘点 `server/common` 下所有 `@Configuration`、`@AutoConfiguration`、`@Component/@Service/@Repository`、`@Bean`、`spring.factories` 与 `AutoConfiguration.imports`。
    - 按基础工具、Web/安全、数据库、缓存、搜索、消息队列、对象存储、可观测性、审计/租户/加密等分类。
    - 对每项记录触发条件、Bean、初始化副作用、外部连接目标、依赖库及当前使用服务。
    - 标记 Spring Boot 自身的 classpath 自动配置可能造成的隐式连接，不能只检查 common 自己声明的 Bean。
  - [x] 2. 定义统一的配置约定与默认行为。
    - 已落实 `meta.common.features.*.enabled` 的独立开关，未配置时默认关闭；补充 `scheduler`、`ai-test`、`log-storage`、`log-query`、`rocksdb-manager` 等已有可选功能的开关。
    - 统一使用 `meta.common.storage.*.enabled` 管理数据库、Redis、Elasticsearch、RocketMQ、对象存储、Kafka Domain Event 等外部能力。
    - 统一使用 `meta.common.features.*.enabled` 管理 trace、audit、metrics、alert、encryption、tenant 等横切能力。
    - 所有可选外部能力和横切功能默认关闭；确需保持兼容的既有服务必须在服务自己的配置文件中显式开启。
    - 为每项配置定义明确的默认值、条件装配边界和启动日志，避免“配置存在但能力未启用”的歧义。
  - [x] 3. 拆分横切功能自动配置。
    - 已拆分 trace、tenant、audit、metrics、alert、encryption 六项配置；所有默认 Bean 支持 `@ConditionalOnMissingBean`，Servlet 条件独立处理；metrics 不再强制依赖 alert。
    - `AiTestService`、`LogQueryService` 及对应 Controller 已增加默认关闭的独立条件；AiTest 通过独立 AutoConfiguration 注册，且要求 trace/metrics/alert Bean 可用；RocksDBManager 也通过独立 AutoConfiguration 按需注册。
    - 将当前 `CommonFeatureAutoConfiguration` 拆分为 trace、tenant、audit、metrics、alert、encryption 等独立自动配置。
    - 每个自动配置分别使用自己的 `@ConditionalOnProperty`，默认不匹配。
    - Web Filter/Aspect/Service/Controller 只在功能启用且应用类型、所需依赖满足时注册。
    - 对默认 Service、Filter、Aspect、Controller 使用 `@ConditionalOnMissingBean` 或等价条件，支持微服务覆盖。
    - 审计 Mapper、Actuator、Micrometer 等依赖缺失时不得产生半初始化 Bean 或启动失败。
  - [x] 4. 审计并改造数据库能力。
    - MyBatis-Plus 默认分页配置已拆分为 `MybatisPlusPaginationAutoConfiguration`，单独要求可选 `PaginationInnerInterceptor`/jsqlparser classpath；缺少分页依赖时仍可使用 common 的 `ConfigurationCustomizer` 与 `MetaObjectHandler`，并新增缺少 jsqlparser 时的回归测试。
    - 已明确数据库 opt-in 边界：`meta.common.storage.database.enabled` 仅控制 common 自己提供的 `GlobalConfig`、`ConfigurationCustomizer`、`MetaObjectHandler` 和默认分页拦截器；Spring Boot JDBC/DataSource/JPA 与 MyBatis-Plus 自动配置始终由服务自己的依赖和 `spring.datasource.*` 决定，不受 common 开关屏蔽。12 个 PostgreSQL 服务显式开启 common database 能力并在自身 POM 声明 MyBatis/PostgreSQL；data-pipeline 使用 ClickHouse 自有数据源并关闭 common database。
    - 已增加 JDBC/DataSource/MyBatis 自动配置默认关闭/显式开启过滤测试、MyBatis 默认 Bean 注册/服务配置覆盖测试、`spring.datasource.url/username/password` 属性绑定测试及服务自定义 DataSource 保留测试。服务仍通过自己的 `spring.datasource.*` 覆盖 URL、账号、密码和连接池参数。
    - common 除 `GlobalConfig` 外，通过 `MybatisPlusDefaultsAutoConfiguration` 提供默认分页拦截器、`ConfigurationCustomizer` 和 `MetaObjectHandler`；默认 Bean 均 `@ConditionalOnMissingBean`，服务配置可覆盖。
    - 通过 Spring Boot 标准 `spring.datasource.*` 由每个服务提供 URL、用户名、密码、驱动和连接池参数；验证服务可只覆盖账号/密码或完整替换 DataSource。
    - 默认 Bean 均允许服务自定义 Bean 覆盖，禁止 common 固定数据库账号、连接地址或连接池实例。
    - 验证关闭数据库能力时 common 不创建数据库专属 Bean；同时确认业务服务自身声明的数据库依赖不会被误关闭。
  - [x] 5. 审计 Redis、Elasticsearch、RocketMQ、Kafka 与对象存储。
    - 已为 Redis/Quartz/Kafka/RocketMQ Spring starter 增加自动配置导入过滤，未启用时不创建 Boot 客户端工厂；同时移除 factory/data-pipeline 未使用的 Redis starter；权限切面改为依赖无 Redis 类型的 `TokenBlacklistChecker` 接口，避免 factory 为可选黑名单校验被迫引入 Redis starter，以及 blockchain/erp-management/mall-social 未使用的 Kafka starter；Zookeeper discovery 默认关闭，Dubbo registry 默认 `N/A`，服务按 `@EnableDiscoveryClient`/Dubbo 使用情况显式开启；common 自有配置继续按独立属性启用。Redis 的 Boot Data 与 Actuator Health 自动配置均受 Redis 开关控制。
    - 为 RedisCacheConfig、MinioConfig、DefaultS3Config 增加自身 classpath 条件，避免宽组件扫描绕过对应 AutoConfiguration 的可选依赖检查；RestClientConfig 增加 Servlet 条件，避免 Reactive 服务宽扫描时注册阻塞式 RestTemplate。 Trace/Audit/Metrics/Alert/AiTest/LegacyAudit 控制器也增加 Servlet 应用条件，防止宽扫描在 Reactive Gateway 注册 MVC Controller。 `GlobalExceptionHandler`/`Resilience4jExceptionHandler` 同样限制 Servlet，Resilience4j advice 增加自身 classpath 条件。
    - Redis、Elasticsearch、RocketMQ、对象存储默认 Bean 增加覆盖条件；Redis 连接工厂改由 Spring Boot 按服务的 `spring.data.redis.*` 创建，不再在 common 中手动构造 Lettuce 工厂，支持 username/password、SSL、cluster/sentinel 和连接池等标准配置；common 仅提供可覆盖的 RedisTemplate/CacheManager。MinIO/S3 与本地存储拆分为 provider-specific 自动配置，选择 local 时不会装配远端客户端。
    - Redis 的 `DistributedCacheService` 使用可选 Caffeine L1 缓存；其 Bean 增加 Caffeine classpath 条件，确保仅声明 Redis 而未声明 Caffeine 的服务仍可使用 RedisTemplate/TokenBlacklistService，不会因可选类缺失导致上下文失败。服务自定义 `TokenBlacklistChecker` 时 common 默认实现按接口类型回退，避免同时注册两个 checker。
    - common 未使用 WebFlux/WebClient；已移除 common 对 `spring-boot-starter-webflux` 的 test-scope 声明，gateway 继续在自身服务 POM 显式声明。
    - RocketMQ producer/consumer 除父开关 `meta.common.storage.rocketmq.enabled` 外，增加独立 `producer.enabled` 与 `consumer.enabled` 子开关，并纳入 `CommonStorageProperties` 的强类型配置模型，避免只使用消息生产的服务也创建 Consumer Bean；catalog/platform 仅启用 producer。Producer 在首次发送时才幂等启动，Consumer 仅在服务显式调用 `start()` 时订阅并启动；未启动时销毁不会调用 shutdown。补充自动配置测试验证两种 Bean 独立注册，并保留懒启动、幂等启动和销毁行为测试。Kafka 只有对应服务显式开启后才允许 Boot 自动配置。
    - RocketMQ Consumer 的 nameserver 不再回退到无效的“未配置”字符串；显式启用 consumer 时必须提供 `rocketmq.client.namesrv`，避免错误配置延迟到启动连接时才暴露。
    - 对 Redis/Elasticsearch/RocketMQ/Kafka/MinIO/S3 等逐项追踪客户端、连接工厂、Template、Producer、Consumer、StorageService 的创建路径。
    - 未显式启用时不创建客户端/连接工厂、不执行 ping/health check/初始化、不启动消费者或后台线程。
    - 显式启用后才装配默认客户端；服务自定义客户端/连接工厂/Template/StorageService 时优先使用自定义 Bean。
    - 检查 Spring Boot 第三方 starter 的自动配置是否会绕过 common 开关；必要时调整依赖为 optional、排除自动配置或提供明确的服务级排除方式。
    - Kafka Domain Event 仅在 Kafka 开关开启且 `KafkaTemplate` 存在时创建；No-op Publisher 需单独设置 `meta.common.features.domain-event.no-op-enabled=true`，默认不注册。 No-op 配置现额外要求 Kafka storage 未启用，避免两种 Publisher 同时 opt-in 时依赖自动配置顺序。
  - [x] 6. 梳理 common Maven 依赖边界。
    - 已将 MyBatis-Plus、MyBatis-Plus Join、jsqlparser、PostgreSQL、JJWT、Redis、Kafka、RocketMQ、Elasticsearch、MinIO、S3、Quartz、Zookeeper Discovery、Dubbo、Resilience4j、SkyWalking trace 及 Redis 本地缓存/连接池依赖改为 Maven optional；common 的测试依赖改为 test scope，不再传递给业务服务；GraphQL/Federation 代码不属于 common，相关依赖已从 common POM 完全移除；gateway、erp-management、scm-inventory、mall-user、mall-trade、mall-catalog 各自显式声明所需依赖；`mybatis-plus-jsqlparser` 由使用 PaginationInnerInterceptor 的 12 个 PostgreSQL 服务直接声明，`mybatis-plus-join` 由使用 MPJBaseMapper 的 catalog/trade/user/platform 直接声明。在 mall-user、platform、mall-catalog、mall-trade、gateway、ai、mall-social、factory、finance、erp-management、blockchain、scm-logistics、scm-inventory 对应 POM 中显式声明当前实际使用的基础设施依赖；data-pipeline 仅保留自有 ClickHouse/MyBatis 所需依赖。
    - 检查 `server/common/pom.xml` 与父 POM 中的依赖管理，区分基础必需依赖和可选集成依赖。
    - SpringDoc MVC UI 已改为 common 的 optional 依赖；全部 13 个 Servlet 服务均在各自 POM 显式声明 `springdoc-openapi-starter-webmvc-ui`，gateway 继续排除 MVC UI 并只声明 `springdoc-openapi-starter-webflux-ui`。Swagger `OpenAPI` Bean 已拆为 classpath 条件自动配置，`SwaggerConfig` 自身也有 classpath 条件，避免宽组件扫描绕过可选依赖边界。
    - 后续发现 platform、blockchain、mall-catalog 的 SpringDoc MVC starter 在两个提交中重复声明；已删除重复 dependency block，保留每个服务唯一的显式声明。
    - JWT helper 已从通用安全 Bean 自动配置拆出为独立 `JwtAutoConfiguration`，增加 JJWT classpath 条件；没有 JJWT 的服务即使开启错误配置也不会加载 `UserJwtUtil`，并补充缺少 JJWT 时跳过的测试。    - RocksDB native runtime 已改为 Maven optional；默认 `logback-spring.xml` 不再引用 RocksDB appender，新增需服务显式通过 `logging.config` 选择的 `logback-rocksdb-spring.xml`；`LogQueryAutoConfiguration`/`LogQueryController` 增加 RocksDB classpath 条件，`RocksDBManager` 不再依赖宽组件扫描注册。当前无服务启用 RocksDB 功能，因此无需给现有服务补充该依赖。 RocksDB appender 的序号改用 AtomicLong，并在重启时从持久化的最后序号加一恢复，避免并发写入竞争和重启后序号回退。 `RocksDBManager` 的 getLogs/cleanExpired/clean 也统一使用 try-with-resources 关闭 RocksIterator，避免 native iterator 泄漏。 common 中剩余 javax.annotation PostConstruct/PreDestroy 已迁移为 Jakarta，Nullable 改为 Spring 的 `@Nullable`，避免 Spring Boot 3 下隐式依赖旧 javax API。 RocksDB Options 改为 try-with-resources，Manager 增加 PreDestroy 关闭数据库并清空引用，过期清理忽略损坏的非数字时间戳 key。 getLogs/clean 的 key prefix 追加分隔符，避免 `order` 前缀误匹配 `order-return` 等相邻类型。 继续静态审查发现 LogRocksDBAppender 与 LogQueryService 会分别打开同一路径，导致 RocksDB LOCK 冲突；现由 LogQueryService 复用活动 appender 的数据库句柄，未启用 appender 时才自行打开，并且只关闭自己拥有的句柄。 LogRocksDBAppender 启动失败时也会关闭已打开的 DB，避免异常路径遗留 LOCK。
    - Lombok 已改为 common optional；gateway/finance/erp-management 因源码使用 Lombok 注解而补充 `provided` 直接依赖，其他使用方已在各自 POM 显式声明。
    - `spring-boot-starter-web` 已改为 common optional；platform/factory/ai/scm-inventory/scm-logistics/finance/erp-management/blockchain 8 个 Servlet 服务补充直接依赖，catalog/trade/user/social/data-pipeline 原本已直接声明，gateway 保持仅声明 WebFlux，避免 common 把 Spring MVC 传递给 Reactive Gateway。
    - CI 编译验证发现 common 含有生成后的 gRPC/Protobuf Java API，且多个服务直接引用这些消息/Stub；已恢复 `grpc-protobuf`、`grpc-stub`、`protobuf-java` 作为 common 公共 RPC API 的必需依赖，仅将没有服务端通道创建代码使用的 `grpc-netty` 传输实现保留为 optional。
    - Redis 配置复查发现 `RedisCacheConfig` 直接引用 optional 的 Caffeine 类型，启用 Redis 的服务因此被迫引入 Caffeine；已拆为独立 `CaffeineCacheAutoConfiguration`，增加 RedisTemplate、Caffeine 与 Spring Cache classpath 条件，Redis 核心能力不再要求 Caffeine。 继续复核发现 Redis 默认 CacheManager 仅按固定 bean name 判断覆盖，无法识别其他名称的服务自定义 CacheManager；现改为按 `CacheManager` 类型回退，Caffeine 次级 manager 仅在存在 `RedisCacheManager` 时创建。
    - common 原先非 optional 传递 `spring-boot-starter-validation`，但 common 源码不使用 Bean Validation；已改为 optional，并为使用 `@Valid`/`jakarta.validation` 的 data-pipeline、platform、scm-inventory、mall-trade、mall-catalog、finance、mall-user 显式声明，factory 原本已有直接依赖。
    - 进一步静态审查发现 common 从未使用 GraphQL/Federation、MyBatis-Plus Join、PostgreSQL driver、Zookeeper discovery starter、Commons Pool、gRPC Netty transport；已从 common POM 移除这些未使用依赖。 继续按 common 源码 import 核查，移除未使用的 Gson、org.json、Commons Lang 和 Commons Codec；保留实际使用的 Commons IO。`SQLIntegerArrayHandler` 改用标准 JDBC `Connection.createArrayOf`，删除未使用的 PGobject 引用。对应服务按需保留直接依赖。 同时移除 common 未使用的 `dubbo-registry-zookeeper`，Dubbo registry provider 由服务自行声明。
    - Elasticsearch provider 原先只检查 `ElasticsearchClient`，但默认实现同时需要 `RestClient` 与 `RestClientTransport`；已在 `ElasticsearchConfig` 增加完整 classpath 条件，避免只引入 Java API 而缺少 HTTP transport 时加载不完整配置。 同时为 `ElasticsearchService` 增加 `@ConditionalOnBean(ElasticsearchClient.class)`，允许缺少默认 transport 时不注册服务适配器，且服务自定义 client 仍可使用该适配器。
    - common POM 与源码 import 的静态依赖审查已完成：区分必需/optional/test scope，删除未使用依赖，修复隐式 Dubbo/PG/Caffeine/Elasticsearch 依赖，并补齐服务直接依赖。全服务 `mvn dependency:tree` 仍列入最终验证阶段。
    - 对可选外部服务 starter/driver 评估 Maven `optional` 或拆分 starter 模块；确保不会因改依赖导致现有服务编译缺类。
    - 已为 13 个 Discovery 服务显式声明 Zookeeper starter，为 Dubbo provider/consumer 服务显式声明 Dubbo starter/registry；Redis 使用服务显式声明 Redis/pool/cache 依赖（gateway、mall-user、platform）；JWT 依赖仅由 gateway/mall-user 显式声明；factory/data-pipeline 不再声明未使用的 Redis starter；12 个 PostgreSQL 服务直接声明 MyBatis/PostgreSQL，且 12 个服务均使用分页拦截器并直接声明 jsqlparser；data-pipeline 保留自有 ClickHouse/MyBatis 依赖并关闭 common database；MyBatis-Plus Join 由使用 MPJBaseMapper 的 mall-catalog/mall-trade/mall-user/platform 声明；common 不再依赖或默认创建 WebClient，WebFlux 仅由 gateway 在自身 POM 显式声明；gateway/platform/catalog 显式声明 Resilience4j。仍需执行 Maven dependency:tree 并按完整服务依赖树复核是否有遗漏。
    - 依赖边界复查发现 `DefaultS3Service` 使用 Dubbo 的 `HttpStatus` 判断 S3 404，但 Dubbo 已是 optional，S3 客户端不应依赖 Dubbo；现改为直接判断 HTTP 404，解除 S3 provider 对 Dubbo runtime 的隐式依赖。
    - MinIO 配置原先将 `minioadmin/minioadmin` 作为默认凭据；改为显式要求服务提供 `minio.accessKey` 和 `minio.secretKey`，避免启用远端存储后意外使用公开默认账号，并补充缺失凭据失败与显式凭据启用测试。
    - S3 provider 移除对容器根目录/项目相对路径的 AWS credentials 文件硬编码，改用 AWS SDK 默认凭据链（环境变量、标准 profile、工作负载/实例角色），并要求显式配置 `aws.region`；补充 region 缺失失败与启用态客户端装配测试。 进一步发现 `application-common.yml` 仍提供 `aws.region=ap-southeast-1`，会掩盖服务缺失配置；已移除公共默认 region，启用 S3 的服务必须在自身配置中指定。
  - [x] 7. 明确微服务启用清单并迁移配置（静态审计完成）。
    - 已迁移已确认的使用方：Redis（gateway/mall-user/platform）、Elasticsearch（mall-catalog）、RocketMQ（mall-catalog/platform）、对象存储（platform）、Quartz（mall-trade）、字段加密（mall-user）、方法日志（mall-trade）；Kafka 已在 mall-catalog、mall-trade、ai、finance、scm-inventory、scm-logistics、factory、data-pipeline 显式开启。
    - 已补齐服务发现配置：13 个 `@EnableDiscoveryClient` 服务显式启用 Zookeeper；已识别 Dubbo provider/consumer 服务显式配置 registry address；data-pipeline 等不使用发现的服务保持默认关闭。
    - mall-trade/mall-catalog 因使用 `MultiTenantMybatisConfig` 已显式启用 `tenant.enabled`；gateway 将 JWT tenantId 写入 `X-Tenant-Id`，由 TenantContextFilter 设置 ThreadLocal。遗留：验证匿名/公共路由无 tenant header 时的行为，以及绕过网关直连服务的租户上下文策略。 代码审查确认：缺少 header 时 Filter 会继续请求且 TenantContext 保持 null；两服务的 TenantLineHandler 对 tenant 表返回 `NullValue`，catalog 的 `tb_product/tb_sku_stock/review` 因此无法按租户查询。匿名商品浏览需要从域名/店铺路由解析 tenantId 或显式定义共享数据策略；不能默认放行空租户。tenant 表写入时缺少 tenantId 的行为也需明确，避免写入 NULL 或约束失败。
    - 已修复 TenantContextFilter 对非数字 `X-Tenant-Id` 直接抛出 `NumberFormatException` 并导致请求异常的问题；现在返回 HTTP 400，且 finally 仍会清理 ThreadLocal。匿名请求缺少 tenant header 的业务策略仍待确定，不以此修复替代租户路由设计。
    - 已补充 `server/common/AUTOCONFIGURATION.md` 服务能力启用矩阵，逐项记录 14 个服务主 `application.yml` 中的 Zookeeper、Dubbo、database、Redis、Elasticsearch、RocketMQ、Kafka、object storage 和 common feature 开关；矩阵明确区分未配置与默认关闭，避免将主配置误当作所有 profile 的最终配置。
    - 已确认（deployment）：`docker-compose.server.yml` 保持 `dev` 默认值；`docker-compose.digital-twin.yml` 仅将 gateway/factory/mall-user 切换到 `prod` 并统一注入 Compose PostgreSQL/Redis 凭据。其余服务仍沿用 dev profile，是否需要随数字孪生栈统一切到 prod，需结合各 Dubbo provider 的数据源和部署范围再决定，不能只改 profile 而遗漏凭据。
    - 已修复（security）：`application-common-prod.yml` 不再为 PostgreSQL/Redis 用户名或密码提供 `admin/123123` 默认凭据；digital-twin compose 对 `POSTGRES_USER`、`POSTGRES_PASSWORD`、`REDIS_PASSWORD` 使用必填变量，避免生产 profile 静默启动弱口令。`.env.example` 已注明使用 prod profile 前必须填写。
    - 已修复（security）：`mall-user-service` 默认管理员密码从公共配置和 Java 属性默认值中移除，仅 dev profile 保留开发密码；prod profile 从 `DEFAULT_ADMIN_PASSWORD` 注入，初始化默认管理员时若密码未配置则 fail-fast。digital-twin compose 将该变量设为必填，`.env.example` 已登记。
    - 已修复（security/config）：移除 Twitter OAuth API key/secret 的源码占位符，统一由 `TWITTER_API_KEY`/`TWITTER_API_SECRET` 注入并修正 `x.secretkey` 属性名；未配置时 OAuth 检查端点明确返回 503。两份 Compose 与 `.env.example` 已补齐可选变量转发。
    - 已修复（Actuator/profile）：原 `application-common.yml` 将 `management` 错误嵌套在 `spring` 下，配置实际未按预期生效；现将默认暴露收敛为 `health,info`，详细健康信息默认隐藏，扩展端点仅在 dev profile 暴露，prod 明确保持最小暴露。
    - 已修复（deployment/discovery）：数字孪生 Compose 中 gateway/factory/mall-user 使用 prod profile，原 Dubbo registry group 仍继承 common 的 `/dev/metawebthree/dubbo`；现 prod profile 独立切换到 `/prod/metawebthree/dubbo`，与 Spring Cloud Zookeeper `/prod/metawebthree` namespace 对齐，并在自动配置文档记录部署边界。
    - 已完成（profile/deployment）：静态核对 14 个服务的 profile 导入与 Compose 覆盖；server 栈保持 dev，数字孪生覆盖层仅将 gateway/factory/mall-user 切换 prod，并为其提供必需的数据源、Redis、JWT、加密及 internal-token 凭据。其他服务不随数字孪生覆盖层隐式切换生产数据源。
    - 已完成静态组件扫描审计：14 个服务启动类的扫描根均限定在服务自身 package，没有扫描 `com.metawebthree.common` 或使用宽泛 common `@ComponentScan`；common 组件通过 `AutoConfiguration.imports` 装配，`spring.factories` 仅保留 LocalConfig 与可选自动配置过滤器，结果已写入 `AUTOCONFIGURATION.md`。
    - 遗留：继续逐服务核对 common 功能类实际注入点与配置开关，确认没有遗漏或误启用。
    - 已完成 internal-token 服务配置复核：HMAC utility 在 14 个服务全部启用；13 个 Servlet 服务全部启用 `internal-token.enabled` filter，Reactive gateway 不注册 Servlet Filter。Data Pipeline 同时保护 REST API 与 WebSocket；其余 common 能力仍需继续逐服务核对。
    - 已为 mall-trade 启用 internal-token utility 与 Servlet filter；Gateway 将 `/mall-trade-service/pay/alipay/callback` 和 `/mall-trade-service/exchange/payment/callback` 从 JWT/RBAC 排除，但仍签发 HMAC 内部令牌。支付宝回调执行 RSA2 签名校验及幂等处理，兑换支付回调执行 `PaymentCallbackSignature` 校验；`docker-compose.server.yml` 向 mall-trade 注入与 gateway 相同的必填 `INTERNAL_TOKEN_SECRET`。 支付回调配置文档已统一为 Gateway 服务发现路径；微信回调当前未实现，不再作为可用回调地址记录。
    - 已为 ai-service 启用 internal-token utility 与 Servlet filter；其 forecasting/route-optimizer HTTP API 均经 Gateway 访问，无发现外部 webhook/callback 控制器。Compose 注入与 Gateway 相同的必填 `INTERNAL_TOKEN_SECRET`。
    - 已为 mall-user-service 启用 internal-token utility 与 Servlet filter；登录、注册、SSO、Passkey、钱包登录及 OAuth 检查等公开路径仍由 Gateway 按既有 JWT 豁免规则处理，但 Gateway 对这些请求仍签发 HMAC 内部令牌。`docker-compose.server.yml` 与数字孪生 prod overlay 均注入共享必填 `INTERNAL_TOKEN_SECRET`；用户服务的内部用户查询入口因此不再可被绕过 Gateway 直接访问。
    - 已为 mall-catalog-service 启用 internal-token utility 与 Servlet filter；商品、推荐、评价、供应商及 GraphQL 子图 API 均经 Gateway 路由，无发现入站第三方 webhook/callback 控制器。Compose 注入共享必填 `INTERNAL_TOKEN_SECRET`。
    - 已为 mall-social、finance、erp-management、blockchain、scm-logistics 五个 Servlet 服务启用 internal-token utility 与 Servlet filter。静态扫描这些服务的 HTTP Controller 未发现入站第三方 webhook/callback；服务 API 均由 Gateway 鉴权后转发。Compose 为五个服务注入共享必填 `INTERNAL_TOKEN_SECRET`。
    - 已完成逐服务 internal-token utility / Servlet filter / 专用 WebSocket 校验矩阵；此前“ai、finance、mall-user、mall-trade、mall-social、catalog、erp-management、blockchain、scm-logistics 未启用 Servlet Filter”的旧审计记录已由后续服务安全 PR 覆盖，不再作为当前状态。现状以矩阵为准：14 个服务启用 utility，13 个 Servlet 服务启用 filter，Gateway 为 Reactive。
    - 已核对 Resilience4j 注解与 common service-governance 开关的边界：`mall-catalog-service`、`platform-service` 显式声明 `resilience4j-spring-boot3` 并使用注解；common starter 为 optional，`service-governance.enabled` 只控制 common 的 `@DubboService` 治理切面/Controller，不控制服务自行引入的注解切面。已更新 `AUTOCONFIGURATION.md`。
    - 修复 common `Resilience4jExceptionHandlerAutoConfiguration` 仅按 classpath/Servlet 自动注册的问题：新增默认关闭的 `resilience4j-exception-handler.enabled`，并在 mall-catalog/platform 显式启用；同时给被宽组件扫描的 Advice 类本身添加同一条件，避免绕过自动配置开关。补充默认关闭/显式启用测试，执行验证留待最终测试阶段。
    - 已核对 `docker-compose.server.yml`：gateway、data-pipeline、factory-service、platform-service、scm-inventory-service 均注入同一个必填 `INTERNAL_TOKEN_SECRET`；更新 `.env.example`，避免部署人员误以为只需配置 gateway/factory。digital-twin overlay 继续复用 gateway/factory 的同一变量。
    - 权限切面核对已完成：所有使用 `@RequirePermission` 的服务均已有对应 checker——mall-user 使用数据库角色/资源关系；factory 使用 MES 与数字孪生角色映射；finance、scm-inventory、scm-logistics 对已声明权限仅授予可信 ADMIN；blockchain 按 USER/ADMIN 区分钱包权限。各 checker 位于服务组件扫描根内，未知角色和未声明权限均 fail-closed。剩余工作仅为最终阶段的 Spring 上下文与权限矩阵测试。
    - 已补齐权限 checker：finance 的已声明 ERP 权限仅授予可信 `ADMIN`；blockchain 的 `USER` 仅可执行自有钱包创建/查询/存取款，`ADMIN` 获得钱包管理权限；WalletController 的 owner ID 统一来自 gateway 注入的 `X-User-Id`，不再接受客户端伪造的 userId。scm-inventory/scm-logistics 为所有已声明服务权限提供 `ADMIN` checker；由于当前没有可验证的供应商/仓库/物流业务角色与数据范围映射，其他角色继续 fail-closed，不臆造授权。Checker 均放在各服务启动类扫描根内。权限策略已同步至 `AUTOCONFIGURATION.md`；自动化验证留待最终测试阶段。
    - 搜索所有微服务对 common 功能类、接口、注解和 Bean 的实际注入/调用。
    - 对实际使用的能力，在对应服务的 `application*.yml` 显式开启；不使用的能力保持关闭。
    - 核对各服务 Servlet/Reactive 类型，确保网关不会加载 Servlet Filter，普通服务不会意外加载 Reactive 专属组件。
    - 对客户定制场景验证可仅替换账号、连接参数或具体 Bean，而不需要复制 common 实现。
    - 已逐项复核 14 个服务的主配置与现存 profile 配置，并按 common feature 类/接口/注解搜索实际使用点：JWT 仅 gateway/mall-user；PageConfig、字段加密仅 mall-user；tenant 仅 mall-trade/mall-catalog；Quartz scheduler 与 `@LogMethod` 仅 mall-trade；Resilience4j 异常转换仅 mall-catalog/platform；Internal Token utility 覆盖全部 14 个服务，Servlet filter 覆盖全部 13 个 Servlet 服务。trace、audit、metrics、alert、AI test、legacy audit、RocksDB 日志/查询/管理、controller logging、common service governance 与 no-op domain event 当前无服务级显式启用，不擅自开启。结果已写入 `server/common/AUTOCONFIGURATION.md` 的跨横切能力矩阵；profile 配置未发现额外 common feature 覆盖。
  - [x] 8. 建立自动配置行为测试矩阵。
    - 已新增测试：横切功能默认关闭/独立启用/自定义 Bean 覆盖；数据库默认关闭、MyBatis 默认分页/填充 Bean 和服务覆盖、缺少可选 jsqlparser 时保留非分页默认 Bean、common database 开关不屏蔽服务自有 JDBC/MyBatis 自动配置；外部存储默认关闭；本地存储不创建 MinIO/S3 客户端；自定义 StorageService 覆盖并验证 MinIO/S3 客户端不创建；MinIO 缺少显式账号密码失败、S3 缺少 region 失败及启用态客户端装配；Redis、Elasticsearch、RocketMQ、Kafka、Quartz 启用态/默认态测试（Redis 覆盖 Spring Boot 属性绑定、服务自定义 ConnectionFactory/RedisTemplate/StringRedisTemplate/CacheManager/TokenBlacklistChecker/DistributedCacheService；Redis/MinIO/S3 配置缺少对应可选类时跳过、Reactive 上下文不注册 RestTemplate、ExceptionAdvice 或 Trace/Audit/Metrics/Alert/AiTest/LegacyAudit 控制器；缺少 Resilience4j 时不扫描其异常 advice）；Redis/Kafka/Quartz/RocketMQ 自动配置过滤器默认行为（包含 Redis Actuator health）；RocketMQ producer/consumer 独立开关、producer 懒启动/销毁、consumer 显式启动/销毁及 nameserver 必填测试；Swagger 类缺失时自动配置与宽组件扫描均跳过测试；Audit/Legacy Audit mapper scan 默认关闭和启用测试；AiTest 依赖条件和 RocksDB manager opt-in 测试；AutoConfiguration.imports 注册清单测试；legacy audit/RocksDB 默认关闭；方法日志/控制器日志默认关闭；Service Governance 默认关闭/显式开启。Zookeeper Reactive wrapper 已移除，后续如需容错必须实现真正替换原 client 的集成方案。
    - 遗留：在 Maven 环境实际运行测试并根据结果修复。
    - 默认配置：可选功能 Bean 不存在，外部客户端不创建，测试不需要启动 Redis/Kafka/ES/MinIO 等外部服务。
    - 启用配置：对应默认 Bean 正确创建，其他未启用能力仍不存在。
    - 覆盖配置：服务自定义 Bean 生效，common 默认 Bean 不重复创建。
    - 数据库配置：验证服务级账号/密码覆盖与自定义 DataSource 替换，不将真实凭据写入测试。
    - 应用类型：分别验证 Servlet 与 Reactive 上下文，确认 Filter/Controller/Aspect 注册边界；已新增 `CommonWebAutoConfigurationTest` 的 Reactive context 用例，确保 Servlet 专属的 RestTemplate/Security/ExceptionHandler 默认装配不进入 Reactive 应用。
    - 连接副作用：使用 mock/spy 或无服务上下文验证未启用时没有连接、健康检查、消费者线程和网络请求。
  - [ ] 9. 完成兼容性与回归验证。
    - 当前尚未执行 Maven 测试/编译；需在可运行仓库的环境中执行 common 与受影响服务验证，并修复实际编译或上下文问题。
    - 已检查最新 master 的 Core Services Tests 工作流：编译与单元测试均在 Maven 模型读取阶段失败，根因是 `server/data-pipeline/pom.xml` 缺少 `</dependencies>`/`</project>` 及原有 build plugin；已恢复完整 POM 结构，并确认 data-pipeline 无 RocketMQ API 使用后移除未使用的 `rocketmq-spring-boot-starter`；待后续工作流验证。
    - 执行 `mvn dependency:tree` 复核所有服务的最终依赖闭包，确认 optional 依赖未意外传递、各服务直接依赖齐全。
    - 执行 `mvn -pl common test`、受影响服务的 test/package 与必要的全量后端编译。
    - 对每个服务启动 ApplicationContextRunner 或 Spring 上下文测试，核对启用清单与 Bean 清单。
    - 检查启动日志，确认未启用的外部服务没有连接失败、重试或健康检查噪声。
    - 更新 common 配置文档和各服务配置示例，记录开关、默认值、覆盖方式及迁移说明。
  - [ ] 10. 清理旧装配入口并验收（装配清理开发已完成，运行时验收归入第 9 项）。
    - 已完成：移除 Redis/Quartz/RocketMQ/对象存储等不应由 common 组件扫描创建的 stereotype；legacy audit、RocksDBManager、log-query 等组件使用独立 opt-in 条件，LogQueryService 改由自动配置注册；Alert/Trace/Metrics/OperationLog 控制器保留必要的 Web stereotype，但增加应用类型、开关和缺失 Bean 条件；AiTestService/AiTestController 与 RocksDBManager 使用显式 AutoConfiguration 注册并支持自定义 Bean 覆盖；ServiceGovernanceController 增加自身 classpath/property 条件。
    - 已完成：移除 `AuditAspect`、`AuditLogService`、`AiTestService` 上冗余的 `@Component`/`@Service`，仅保留对应 AutoConfiguration 的显式 `@Import` 注册；common 无 `@ComponentScan`，`spring.factories` 仅保留 `LocalConfig` initializer 与 optional auto-configuration import filter，`AutoConfiguration.imports` 只保留正式自动配置入口。
    - 测试任务：验证 AutoConfiguration 导入顺序、条件报告、默认关闭、服务自定义 Bean 覆盖和 Servlet/Reactive 注册边界；确认未启用能力无外部连接副作用。与第 9 项统一执行，不单独提前启动外部服务。
  - 当前状态：已修复 common POM 的 XML 格式错误，并继续清理会绕过 opt-in 的旧配置与组件注册入口；新增方法日志/控制器日志、JWT、PageConfig、InternalToken 独立开关，并将 Service Governance 改为默认关闭。Maven 验证、最终依赖树检查及完整组件扫描审计尚未完成，整体任务保持未结案。

- [x] 过滤并迁移非网关服务间调用，为 internal-token 全量开启铺路。
  - 已完成：`FederationRouter.executeOnSubgraph` 子图调用注入 `X-Internal-Token` 并补断言测试；`@ConditionalOnMissingBean` 改为按 bean name 限定；两个生产真实 HTTP client 加 `matchIfMissing=true` 使 prod 上下文可启动。
  - 网关信任边界审查发现外部请求可预置 `X-User-Id`/`X-User-Role`/`X-Tenant-Id`/`X-Internal-Token`/`X-Original-Token`，且 `ClientIpHeaderFilter` 通过追加方式写入 `X-Client-IP`；已在 UserAuthFilter 入口清除不可信身份/token headers，校验后用 set 写入 JWT claims，只对已验证请求传递 Original-Token；ClientIpHeaderFilter 清除并重写客户端 IP。
  - GraphQL Federation 原先只给 subgraph 注入 internal token，没有透传 UserAuthFilter 已验证的 user/role/tenant/client-ip/original-token，导致子图权限与租户上下文丢失；现由 GraphQLHandler 将当前请求 headers 传给 FederationRouter，Router 只复制 allowlist 中的可信上下文并重新生成 internal token，不转发 Authorization 或客户端自带 internal token。 同时修复 root-field 代理遗漏 `operationName` 的问题，避免多 operation 文档在子图端无法选择 operation。 对 `_entities` 二阶段解析也通过 GraphQLContext 传递同一组可信 headers，避免只有 root-field 直代理路径保留租户上下文。
  - 已完成（inventory）：确认 DOM、inventory、warehouse 同属 `scm-inventory-service`，生产环境的库存查询改为直接调用 `InventoryApplicationService.queryBySku()`；删除生产 `InventoryServiceHttpClient`，数据库异常不再被吞掉或伪装成零库存。dev profile 的显式 mock 保留。
- 已完成（warehouse）：删除生产环境 `WarehouseServiceHttpClient`，改为直接调用同一服务内的 `WarehouseApplicationService.queryWarehouse()`，移除自 HTTP、RestTemplate、伪造响应 DTO 及吞异常返回 null 的路径。dev mock 保留。
- 已修复（warehouse）：`listWarehouses(status)` 不再固定返回空列表；Repository 增加可选状态筛选查询，Application Service 映射并返回仓库 DTO。
- 遗留（warehouse distance）：仓库模型没有经纬度字段，DOM 订单只提供区域字符串；当前 50/200/500/9999 距离值仍是估算占位，不能作为真实运输距离或运费依据。需先确定仓库/收货地址坐标模型与地理编码来源，再实现真实距离计算。
  - 已完成：`docs/service-dependency-snapshot.md` 修正 `UserQueryPortImpl` 已改纯 Dubbo（删除过时的 HTTP 直连描述），并按本轮补全的映射更新 admin 前缀清单。（fffdaed3）
  - 已修复（data-pipeline）：`/ws/dashboard` 增加 HMAC `X-Internal-Token` + `X-User-Id` 握手校验；移除 `setAllowedOrigins("*")`，默认仅同源，允许通过 `DATA_PIPELINE_WS_ALLOWED_ORIGINS` 显式配置来源；服务显式启用 common internal-token、Zookeeper discovery，并通过 gateway `lb:ws://data-pipeline` 路由，Compose 向服务注入与 gateway 相同的 `INTERNAL_TOKEN_SECRET`。
  - 已启用 Data Pipeline Servlet internal-token filter，覆盖 `/api/analytics/**`、`/api/lineage/**`、`/api/olap/**` REST 接口与 WebSocket 握手；Gateway 将 `/data-pipeline/api/**` 统一限制为 ADMIN，WebSocket 路径原有 ADMIN 限制保留。
- 已修复（data-pipeline）：Dashboard WebSocket 只允许 `ADMIN` 角色；服务端握手拦截器和 gateway RBAC 双重限制，避免普通用户或租户管理员接收跨租户聚合指标。
- 已完成：工厂数字孪生与 data-pipeline dashboard WebSocket 共用 `common.websocket.GatewayAuthenticatedHandshakeInterceptor`，统一验证 gateway HMAC internal token 与 userId，并向 session attributes 传递 userId/userRole/tenantId；common 对 `spring-websocket` 采用 optional 依赖，WebSocket 服务自行声明 starter。
- 已修复：`InventoryAlertNotificationListener` 的 IN_APP 通知改为调用 platform `MessageService` Dubbo RPC，按 `notifyUsers` 中的用户 ID 分别发送，不再通过 `/notification/send` HTTP 接口或生成 internal token。EMAIL/SMS/DingTalk 仍使用部署配置的外部服务 URL/Webhook。
- 已修复（trade）：对账 IN_APP 通知改为调用 platform `MessageService` Dubbo RPC，按 `payment.reconciliation.notification-recipient-ids` 中配置的用户 ID 分别发送；移除内部 `/notification/send` HTTP 依赖。同时修复对账平台 API 与 DingTalk Webhook 的 `@Value` 前缀错误，使其与 `application.yml` 的 `payment.reconciliation.*` 层级一致。
- 已完成静态 HTTP 调用审计：生产服务间业务调用使用 Dubbo；其余 HTTP 客户端为外部钱包/银行/支付/通知/LLM/向量库/链 RPC，或 gateway 明确豁免的 GraphQL Federation 与 OpenAPI 文档读取。移除 catalog/trade 未使用的 WebClient Bean 和 WebFlux starter，catalog 未使用的 RestTemplate 配置，finance/DOM 重复的 RestTemplate Bean；trade 外部支付 API 继续使用 common 提供的 RestTemplate。AI capability provider 原先将 `DEMAND_FORECASTING*` 回调 `localhost:8082`，实际对应本服务内的 ForecastingController；现改为直接调用 ForecastingCommandService/ForecastingQueryService，不再 HTTP 自调用。其他 AI runtime URL 取消 localhost 默认值，只有显式配置 `AI_*_URL` 时才启用外部 HTTP endpoint。
  - 已完成迁移验收静态核对：生产环境没有发现未迁移的跨服务业务 HTTP 调用；保留项均为外部集成或 gateway Federation/OpenAPI 特例。仓库距离占位依赖坐标与地理编码数据模型，通知 URL/收件人属于部署配置，不属于内部服务调用迁移范围，分别保留在对应任务中。
- 遗留（MEDIUM）：EMAIL/SMS 服务 URL 仍由部署环境配置；库存预警与对账通知的收件人 ID 需配置有效用户 ID。

- [ ] 把 `apps/client` 与 `apps/backstage-admin` 的测试覆盖补齐。
  - 已完成：`jest.config.js` 的 `collectCoverageFrom` 改为精确列出被测试模块（`src/lib/{api,auth,responsive,performance,payment}` + 3 个组件 + `AuthContext`），覆盖率从 0% 升至 statements 88%/branches 80%/functions 89%/lines 90%，50% 阈值真实生效；CI client job 已由 ed93b294 加入；删除重复的 `useInfiniteScroll.test.ts`，保留更完整的 `__tests__` 版本。（b4a999bf）
  - 遗留（HIGH，client）：五维仍未全覆盖——结构仅 3 个组件测试；响应式只测纯函数 `breakpoints.test.ts:3-17`；视觉仅手工单屏 `e2e/visual.spec.ts`；性能仅 hook 单测；可访问性仅 `ErrorBoundary.test.tsx` 一次断言、无 axe。backstage-admin 已通过（11 个 spec / 52 用例、真实 e2e 视觉基线）。
  - 建议：补结构/响应式/视觉/性能/a11y 测试（视觉多设备需真机环境，a11y 需引入 axe）；覆盖率列表随新增测试模块同步。

- [ ] 清理两个客户端里的代码原则违规项。
- 已修复（admin/payment）：Tab 切换回调使用 Element Plus 的 `TabPaneName`，不再使用 `any`；KYC 审核提交前校验审核记录 ID，避免空 ID 发起请求。
- 已修复（admin/settlement）：结算确认、处理、完成、失败、取消和退款操作将异常统一收窄为 `unknown`；用户取消不提示错误，真实失败通过共享 `getErrorMessage` 显示操作失败信息。
- 已修复（client/scanner）：Web 扫码器增加媒体请求代次控制；停止扫描或组件卸载后，迟到的 getUserMedia 结果会立即释放媒体轨道，play 失败也会清理资源；异常按 `unknown` 处理。
- 已修复（admin/traceability）：产品和追溯 DTO 与后端实际返回字段对齐；查看追溯通过 productId 查询真实 traceId，按 traceId 读取记录和事件；验证商品时从追溯记录读取 batchNumber，不再使用列表中不存在的字段；状态筛选调整为后端支持的 ACTIVE/INACTIVE。
- 已修复（blockchain/traceability）：产品列表增加 productId 模糊筛选，列表查询与总数统计共用筛选条件；分页参数在服务端进行正数与最大 pageSize 校验。
- 本轮上述修改均未执行构建或测试，按任务约定留待最终验证。
- 已修复（admin/live）：直播间、主播、直播订单、直播商品和直播评论页面统一按 `CommonResult<T>` 读取响应；分页列表从 `response.data.data/total` 取值，房间详情从 `response.data` 取值，移除 5 处 `as any` 响应断言，并将直播间/主播列表 loading 状态收敛到 `finally`。本轮仅做静态代码修改，未执行构建或测试。
- 已修复（admin/social-commerce）：拼团活动、分享奖励、分销关系、社群和拼团订单 5 个列表均按 API 的 `CommonResult<{ data, total }>` 结构读取 `response.data.data/total`，移除 10 处 `as any`；5 个列表的 loading 复位统一移至 `finally`，tab-change 参数由 `any` 收窄为 `string`。
- 已修复（admin/after-sale）：售后分页列表按 API 声明的 `CommonResult<{ data, total, pageNum, pageSize }>` 读取 `response.data.data/total`，移除不必要的 `as any`，并将 loading 复位移至 `finally`。
- 已修复（admin/digital-twin）：设备、车间、产线、告警列表直接使用 API 已声明的数组类型，移除 4 处冗余 `as any`；告警规则表单改用 `Record<string, unknown>`，状态标签映射改为明确联合类型。
- 已继续清理（admin/digital-twin）：9 处异常捕获从 `any` 收窄为 `unknown`，不再将未知异常隐式视为任意对象。
- 已修复（admin/mall-supplier）：供应商列表 API 已明确返回 `CommonResult<MallSupplier[]>`，页面改为直接读取 `res.data`，移除 `as any` 及错误的兼容性回退分支。
- 已修复（admin/live-comment）：评论查询 loading 状态统一在 `finally` 中复位，避免成功/失败分支分别维护状态。
- 已修复（admin/PMS 商品）：批量删除不再向 API 数据行写入动态 `selected` 属性；改由独立选择状态接收 Element Plus selection-change，并在列表刷新后清空，修复取消选择后旧商品仍可能被批量删除的问题。
- 已修复（admin/notifications）：批量删除原先没有表格选择列，且通过未声明的 `selected` 属性读取选择状态，导致无法正常选择记录；新增 selection 列和独立选择状态，刷新后清空。
- 已清理（admin/MES）：排程订单表单优先级直接使用 `ScheduleOrder` API 契约中的 `SchedulePriority`，非一致性处置类型使用 `DispositionType`，移除两处 `as any` 并让空值只在构建请求时转为 `undefined`。
- 已清理（admin/equipment）：设备点检与维护计划页面使用 API 导出的 `Equipment`、`CreateChecklistRequest`、`CreateMaintenancePlanRequest` 类型；移除 equipmentList 的 `any[]` 和创建 payload 的 `as any`。
- 已清理（admin/equipment）：设备列表状态筛选直接使用 API 导出的 `EquipmentStatus` 联合类型，移除状态查询参数的 `as any`。
- 已清理（admin/production）：生产订单表单优先级直接从 `ProductionOrder` 推导，生命周期动作统一返回 `ProductionOrder`，列表响应去除冗余类型断言。
- 已清理（admin/developer-portal）：开发者、API Key、订阅、OAuth、用量和文档响应移除不必要的 `as any`；动态记录类型改用 `Record<string, unknown>`，异常捕获改为 `unknown` 并保留取消操作判断。
- 已清理（client/performance）：`useThrottle`、`useMemoizedFn`、节流回调工厂及 `useCallbackRef/useStableCallback` 的泛型约束由 `any[]/any` 改为 `never[]/unknown`，保留参数与返回类型推导，不再用 any 放宽回调签名。
- 已修复（client/product）：商品评价请求增加 productId 未就绪保护、切换商品时重置加载状态，并忽略已失效请求的迟到结果，防止旧商品评价覆盖新商品；移除评价组件未使用的商品名称/颜色 props。
- 已重构（client/product）：商品操作栏与商品信息组件移除 `any` props，使用明确商品/秒杀数据和主题颜色类型；删除未使用的颜色 props 及调用参数。
- 已继续清理（client/product）：SKU 选择器的主题颜色参数改用应用颜色类型；商品信息行的颜色和文本样式参数分别改用应用颜色类型与 React Native `StyleProp<TextStyle>`，移除剩余宽泛 `any` 样式参数。
- 已重构（client/product-detail）：商品详情页的商品模型、主题颜色、HTML 内容、SKU 选择回调、秒杀信息及容器状态改用明确类型；移除详情页多处 `any` props 与状态断言，秒杀结算参数要求有效的 FlashInfo。
- 已修复（client/product-detail）：秒杀商品接口响应增加运行时结构校验、HTTP 状态检查和路由 ID 归一化；商品切换时清空旧秒杀信息，并忽略已失效请求的迟到结果。
- 已清理（client/product-detail）：加入购物车 payload 使用 `addItem` 参数类型的 `satisfies` 校验，移除最后一处 `as any`；SKU 选项直接使用当前明确的默认数据，不再通过类型断言读取 `ProductDetailVM` 未声明的 `specs/skus` 字段。本轮修改未执行构建或测试。
- 已清理（client/recommendations）：移除 RelatedProducts 未使用的 productId/colors props 及调用参数，组件接口仅保留实际参与推荐查询的 userId/scene。
- 已清理（client/errors）：登录、注册、密码重置和订单评价提交的异常捕获由 `any` 收窄为 `unknown`，只在 `instanceof Error` 后读取 message。
- 已修复（client/icons）：登录页不再通过 `as any` 使用 IconSymbol 未支持的 `logo.wechat` 名称，改用已注册的消息图标；首页分类图标数组显式使用 `IconSymbolName`，移除图标强制断言。
- 已重构（client/home）：广告与闪购内容映射统一接受 `unknown` 并进行对象/数组/字段校验；闪购响应增加 HTTP 状态检查，非法商品记录被过滤，移除 HomeContainer 中的 `any[]/any` 数据映射。
- 已继续清理（client/order/profile/refund）：订单地址和个人统计组件的主题颜色参数改为应用颜色类型，移除个人统计组件未使用的主题状态；退款历史列表及其子组件改用明确记录类型，移除 `any[]/any`。
- 已继续清理（client/order）：订单商品列表使用 `OrderItemViewModel` 约束商品数组、回调和行组件；订单信息组件直接使用 `OrderDetailViewModel`，移除订单展示路径中的 `any`。
- 已修复（client/order）：订单商品行原先直接引用未定义的 `t`，现由列表组件传入已翻译的 review label；列表 key 使用 `productId` 与索引组合，符合 `OrderItemViewModel` 实际字段。
- 已修复（client/order）：订单详情展示适配 `OrderDetailViewModel` 的可选字段，创建/支付时间与支付方式支持缺省值，订单号显式转为字符串；收货地址可选字段在组件边界归一为空字符串。
  - 已重构（client）：品牌关注页 controller 拆分为加载 Hook 与动作 Hook，函数长度限制通过静态扫描。
  - 已重构（client）：拆分物流分享/拨号动作、Passkey 页面 controller、扫码事件 handlers、优惠券加载 Hook、浏览历史加载/清理/动作 Hook、收藏加载/动作 Hook；注册密码字段组件压缩到 20 行以内。以上 7 个文件静态扫描均无超过 20 行的函数，且小于 500 行。
  - 已重构（client）：拆分 checkout action/context 构建与初始化/聚焦刷新 Hook，缩短 checkout screen 和 review payload builder；扫描 `checkout.controller.ts`、`checkout.tsx`、`orders/[id]/review.tsx` 后，函数均不超过 20 行，文件均小于 500 行。
  - 已重构（admin）：按单函数不超过 20 行拆分商品批量操作、银行对账保存/编辑、现金流预测版本/保存、资金划转保存流程；验证这 4 个页面文件均小于 500 行，扫描到的函数均不超过 20 行。
  - 已重构（client/search）：将超过 20 行的 `SearchHistorySection` 拆分为独立 `SearchHistoryTag` 组件，保持历史项展示和点击行为不变。
  - 已重构（admin/i18n）：将 4,000 行级的 `en-US.ts`、`zh-CN.ts` 拆分为按业务域分组的 locale 模块，单个模块均控制在 500 行以内，入口文件只负责组合；同时删除两份 locale 中重复且内容完全相同的 `assetCard` 顶层键。
  - 已清理（client/admin）：按 `CODE_PINCEPLES/CODE_PRICEPLES` 删除已扫描文件中的解释性注释与注释掉的旧配置，覆盖 API 模块、权限/订单 store、locale、Vite/ESLint/Metro/Jest/Detox 配置、Expo 模块及 OMS/SMS/UMS/AI Warehouse 页面与组件；未修改运行逻辑。全量注释扫描及其余命名、函数长度、文件长度、抽象边界等规范审计仍未完成。 已继续清理 scanner-module example 的入口与 Metro 配置注释。
- 已重构（client/types）：支付方式图标改用 `IconSymbolName` 联合类型，补齐消息、钱包、信用卡图标映射，移除 `PaymentSection` 的 `as any`；订单快捷入口的颜色、Expo Router 路由和图标均改为明确类型，并移除未使用主题状态；浏览器内存信息读取通过扩展 `Performance.memory` 类型消除 `any`。对应 PR #338–#340 已合并。
- 已清理（comments）：移除两个客户端 33 个 first-party source/style/config 文件中的解释性注释和注释掉的旧配置；Java enum/ABI 生成器不再输出注释，保留 Expo prebuild 识别所需的 generated-region 标记。PR #361 已合并。仍需检查后续新增代码、其他未纳入扫描的目录及命名/函数长度/文件长度/抽象职责违规。
- 已重构（client/types）：无限滚动列表的 keyExtractor 改为安全检查对象 `id`，不再将泛型数据强制断言为 `any`；虚拟列表项和取值接口改用 `unknown`。对应 PR #341 已合并。
- 已重构（admin/types）：AI Warehouse 页面按 API envelope 使用明确的能力、库位推荐、需求预测、补货建议和异常结果类型，移除响应 `as any` 和未声明的 `capabilityId` 回退；Pokayoke store 使用独立 `CreateRuleRequest`/`UpdateRuleRequest`，移除 API 调用 `as any`。对应 PR #344–#345 已合并。
- 已重构（admin/errors）：labor detail 使用 Operator/OperatorStatus/SkillLevel 类型并显式报告加载失败；tenant confirmation 的 cancel 与真实失败分流；scheduling overdue 加载失败和资源取消异常不再吞掉。PR #360 已合并。
- 已修复（admin/digital-twin）：告警创建/确认/解决及设备注册/状态更新后同步刷新列表与统计；统一刷新等待所有数据加载并控制 loading；告警规则表单与 API 请求使用明确 `AlertRuleForm` 类型。PR #359 已合并。
- 已修复（client/auth）：首页与商品关联推荐不再以固定用户 ID `1` 代替游客身份；未登录时首页回退普通热销商品，关联推荐不发起要求 userId 的个性化 GraphQL 请求，点击行为也仅对真实登录用户记录。PR #347 已合并。
- 已重构（client/icons）：`ProfileMenuCell` 图标参数改用 `IconSymbolName`，移除 `as any`；补齐 profile/home/category、搜索、购物车、Passkey、位置、评分等 Android Material Icons 映射，使 Android 与 iOS 使用的 SF Symbol 名称保持一致。PR #348 已合并。
- 已修复（client/icons）：补齐 `house`、`cart`、`message`、`heart`、`wand.and.stars`、`lock.shield.fill` 和 `apple.logo` 的 Android 映射；登录页不再使用不受支持的 WeChat/Apple 图标名称或 `as any`。PR #352 已合并，重复 PR #351 已关闭。
- 已重构（client/query）：移除 React Query AsyncStorage persister 配置中不必要的 `as any`，直接使用 AsyncStorage 的原生存储类型。PR #353 已合并。
- 已重构（client/payment）：支付 SDK 错误统一使用 `unknown` 并安全提取 code/message；支付分发器改用方法名与参数相关联的 tuple union，移除参数强制类型断言。PR #362 已合并。
- 已重构（admin/qc）：SPC 与缺陷代码管理的启用、停用、删除确认处理将 catch error 从 `any` 改为 `unknown`，保留取消分支和现有错误提示。PR #363 已合并。
- 已修复（admin/forecasting）：创建预测不再通过本地 `any` raw HTTP wrapper 重复实现 endpoint，改用 `forecasting.ts` 已定义的 `createForecastAPI` 请求类型。PR #364 已合并。
- 已修复（admin/traceability）：产品列表使用 `ProductInfo[]`；查看追溯时先按 productId 获取真实 traceId，再加载最新 TraceRecord，不再将 productId 冒充数字 traceId；产品 ID 搜索条件已接入 API。移除列表、行和图标的 `any`。PR #367 已合并。
- 已重构（admin/dashboard）：BI 安全库存和生产分析状态改用 API 返回类型；客服聊天滚动容器使用 Element Plus `ElScrollbar` 实例类型与 `setScrollTop` 方法，移除 `any`。PR #368 已合并。
- 已重构（admin/review/settlement）：review 和 settlement 错误处理统一使用 `unknown`，review 使用共享错误消息规范化器；库存 ABC 查询参数改用 `classifyInventoryAPI` 的精确字段类型。PR #369 已合并。
- 已重构（admin/cash/user-action）：用户行为删除行按 `{ id: number }` 和已登记操作 key 定型；现金计划、转账、银行对账查询直接使用 API 的精确参数类型，移除三个 `Record<string, any>`。PR #365 已合并。
- 已重构（admin/errors）：新增共享 `getErrorMessage(error, fallback)`；budget/RMA 与 QC trigger rule、non-conformance、inspection type、inspection plan、inspection item 的 catch 均改用 `unknown`，保留原取消处理和错误文案。PR #366 已合并。
- 已重构（client/flash-checkout）：主题颜色参数改为 `AppColors`，提交错误改为 `unknown` 并安全提取 Error message，移除 `any`。PR #354 已合并。
- 已重构（client/refund）：退款页订单状态/视图 props 改用 `OrderDetailViewModel`，退款历史使用明确模型；API 返回值从 `unknown` 校验并过滤无效记录后再进入 UI。PR #355 已合并。
- 已修复（client/product）：产品详情映射真实 `goodsEntityId` 为 SKU ID，购物车和普通/秒杀结算不再错误回退商品 ID；当前详情 API 未提供规格选项，因此移除伪造颜色/尺寸，缺少有效 SKU 时阻止加入购物车。加入购物车现在等待 API 完成并处理失败。PR #356 已合并。 另补充：购物车 API 返回非正数 ID 时按失败处理，不再误报加入成功（PR #358 已合并）。
- 已重构（client/recommendations）：关联商品组件从 GraphQL `recommendationsByScene` 结果推导推荐项类型，移除 `any` 状态/props 和响应强制断言，并过滤 nullable item 后再渲染。PR #349 已合并。
- 已重构（client/comments）：商品评论组件的 comment DTO 从生成 API 返回类型推导，评论状态/子组件/主题参数不再使用 `any`；新增 chatbubble 与 star 图标映射。PR #346 已合并。
- 已重构（client/recommendations）：首页推荐项类型从 GraphQL mutation 返回结构推导，移除 `any` payload/item 映射并过滤 nullable item，映射统一通过 `toRecommendationProductItem` 完成。PR #350 已合并。
- 已修复（client/icons）：通知页使用的 `gear`、`shippingbox`、`tag.fill`、`bell`、`bell.fill`、`bell.slash`、`chevron.left` 增加明确 Material Icons 映射；通知图标改用 `IconSymbolName`，服务端传入未知图标时回退到通知类型默认图标，移除两处 `as any`。PR #343 已合并；重复 PR #342 已关闭。
  - 已完成：删除 8 个无引用文件（死组件 `components/product/SKUSelector.tsx` 旧版 + 5 个 Expo 模板残留 Collapsible/ExternalLink/HelloWave/ParallaxScrollView + 2 个 OrderSignature Demo/Beta + 引用旧组件的 `[id].tsx.backup`）；client tsc 0 错误、Jest 14 suites/125 tests 全通过。（e49a6beb）
  - 已完成（client）：端口与阈值配置化——`baseUrl.ts` 的端口改由 `EXPO_PUBLIC_API_PORT` 覆盖（非法值回退 10081）、`client.ts` 的 timeout/retryTimes/retryDelay 改由 `EXPO_PUBLIC_*` 覆盖，均登记到 `.env.example`，补 2 个端口回退测试；tsc 0 错误、Jest 14 suites/127 tests 通过。（d6a15e45）
  - 已修复（client）：API 拦截器不再在 `interceptors.ts` 模块导入时修改全局 `apiClient`；改为 `initializeApiInterceptors()` 内幂等注册，并由 Expo 根布局显式初始化。
- 已清理（client）：移除 API 拦截器逐请求的 request/response `console.log` 调试输出，保留错误和业务异常日志，避免生产环境每次请求都产生无效控制台噪声。
- 已修复（client）：`ApiClient` 统一通过 `Headers` 规范化 RequestInit headers，避免 `Headers` 实例/tuple headers 被对象展开丢失；错误响应体先读取文本再尝试 JSON 解析，避免 JSON 解析失败后重复读取已消费 body；POST/PUT/PATCH 对 `false`、`0`、空字符串和 `null` 等 falsy payload 仍正常 JSON 序列化。
- 已修复（client）：`AuthContext` 原先从 tokenStorage 导入的 `setToken` 被同名 React state setter 遮蔽，登录流程只更新内存状态、未持久化 token；现将存储函数显式别名为 `persistToken`，状态 setter 改为 `setAuthToken`，并删除未使用的 `DEFAULT_USER_ID` 导入。
- 已重构（client）：通知页拆分为 controller hook 与独立 view；API 请求从 `AuthContext.userId` 读取当前用户 ID，不再使用 `DEFAULT_USER_ID`；通知分类、时间描述、确认弹窗和错误反馈统一接入中英文 i18n，并为返回、全部已读、分类切换及通知卡片补充无障碍语义。自动化验证留待最终测试阶段。
- 已重构（client）：`AuthContext` 统一通过 `persistSession()` 持久化密码、SSO、手机号及通用登录会话，并通过 `loadUserProfile()` 统一校验和缓存用户资料，减少重复存储逻辑。
- 已重构（client）：将认证 API 请求、会话持久化/恢复、用户资料加载、手机号/SSO 登录和注册流程提取到 `contexts/auth/authSession.ts`；`AuthContext.tsx` 仅保留 React 状态编排，删除注册 payload 的 `any` 类型。
- 已修复（client）：SecureStore token TTL 元数据缺失或非数字时不再被视为永不过期；`getToken()` 返回 null，显式清理会删除无效会话；`setToken()` 对非正数或非有限 TTL 回退到默认 TTL。
- 已修复（client）：用户信息刷新失败时原 `clearAuthState()` 只清理持久化存储，没有重置已设置的内存认证状态；现统一在 finally 中清除 user/token/userId/authenticated 状态，logout 复用同一清理路径。
- 已修复（client）：恢复登录状态和密码/SSO/手机号登录时统一验证 userId 必须是正安全整数；缺失或非法 ID 不再建立已认证状态，恢复时清除损坏的持久化会话。
- 已修复（client）：`app/search.tsx` 将样式表提取至 `app/search.styles.ts`，页面逻辑文件从 652 行降至 473 行。
- 已修复（client）：`app/orders/index.tsx` 将样式表提取至 `app/orders/orders.styles.ts`，页面逻辑文件从 584 行降至 433 行。
- 已修复（client）：`app/auth/login.tsx` 的状态/验证/登录动作提取至 `login.controller.ts`，样式提取至 `login.styles.ts`，UI 文件从 607 行降至 315 行。
- 已修复（client）：`app/checkout.tsx` 的订单创建、支付流程、状态管理和加载逻辑提取至 `checkout.controller.ts`，UI 文件从 560 行降至 111 行。
- 已重构（admin）：`views/oms/order/orderDetail.vue` 的状态、API 操作和格式化逻辑提取至 `useOrderDetail.ts`，页面从 756 行降至 409 行；移除没有后端实现的站内信假成功流程与无事件处理的取消按钮，并修正关闭订单弹窗的 `v-model` 绑定。
- 已重构（admin）：`views/hrm/index.vue` 的部门/员工状态、API 操作、表单构建与选项提取至 `useHrm.ts`，页面从 694 行降至 350 行；补齐缺失的 `hrm` 中英文 locale，移除硬编码状态/提示文案，并修复初次加载未填充部门下拉列表及部门 CRUD 后未同步刷新选项的问题。
- 已重构（admin/MES）：`views/mes/scheduling/index.vue` 的调度状态与操作提取至 `useScheduling.ts`，页面从 617 行降至 333 行；通过现有 `updateResourceAPI` 实现资源编辑与状态更新，移除“功能即将推出”占位逻辑，并将工单分页和排程编号筛选改为真实的前端计算分页/过滤。
- 已重构（admin/MES）：`views/mes/traceability/index.vue` 的追溯查询、链路操作与创建流程提取至 `useTraceability.ts`，页面从 558 行降至 364 行；追溯码筛选改为实际本地过滤，创建请求移除 `any` 断言，追溯类型/来源选项改为响应式翻译，校验与查询错误补齐中英文文案。
- 已修复（admin/i18n）：`orderDetail.vue` 的收货人、商品、费用、操作记录及弹窗表单文案全部改为现有中英文 locale key，页面不再包含硬编码中文。
- 已修复（admin/i18n）：财务报表页面的表格列、标签页、日期占位、查询/导出按钮、空状态、报表标题及试算平衡提示全部接入中英文 locale；数字格式按当前 locale 显示。
- 已修复（admin/i18n）：商品属性编辑页的 SKU 表格、库存/价格操作、图片/参数/详情表单、步骤按钮及属性值校验提示全部改为中英文 locale key，页面与 composable 不再包含硬编码中文。
- 已重构（admin）：用户管理页从 537 行拆分为 281 行页面与独立 `useUserManagement.ts`；表格、搜索、详情/编辑弹窗、状态与删除确认及反馈全部接入中英文 locale；移除后端未提供创建 API、点击后只提示“不支持”的新增用户入口，并区分取消确认与实际操作失败。
- 已清理（client）：优惠券列表移除指向不存在页面的伪点击跳转并用运行时类型守卫解析 API 数据；个人资料和钱包页移除 `any` 断言；钱包操作图标改为受 IconSymbol 名称类型约束，并补齐对应 Material Icons 映射。
- 已重构（client API）：`ApiClient` 增加类型化 query 参数支持，统一编码数组/基础类型并跳过 nullish 值；修复品牌与订单查询原先把参数对象当作 `RequestInit` 传入而未编码到 URL 的问题；移除 API 响应拦截器及请求参数中的 `any` 断言，购物车/用户资料 mutation 改为 `Record<string, unknown>`。- 已清理（client API）：`ApiError.fromResponse()` 对未知响应体使用运行时类型收窄，不再将任意 `message/code` 直接断言为字符串；React Query 的查询键参数与未生成 schema 的 GraphQL mutation variables 改为 `Record<string, unknown>`。
- 已清理（client）：`src/lib/api/baseUrl.ts` 与 `contexts/AuthContext.tsx` 的解释性注释已删除；`AuthContext` 登录会话持久化与用户资料加载已抽为共用函数。
- 已修复（client/member actions）：品牌关注页和浏览历史页移除 `DEFAULT_USER_ID`，改用 AuthContext 登录态并通过带 Bearer token 的 `apiClient` 调用现有 `MemberActionController`；实现取消品牌关注、删除单条浏览记录和清空浏览历史，使用中英文 i18n 与无障碍标签。按后端 `BrandAttention`/`ReadHistory` 实际字段修正响应映射；后端列表接口返回完整列表，移除原本重复请求同一完整列表的伪分页。
- 已修复（client/favorites）：收藏页与商品详情收藏操作移除 `DEFAULT_USER_ID`，改用 AuthContext 登录态和 Bearer token `apiClient`；按 `ProductCollection` 的 `productId/productName/productPic` 字段映射，修复商品跳转/删除 ID 错误，并移除全量列表接口上的伪分页；补充收藏商品打开/取消收藏的中英文无障碍标签。未运行构建或测试，留待最终验证。
- 已修复（client/cart）：购物车 hook 移除 `DEFAULT_USER_ID`，所有读写请求使用 AuthContext 当前 userId；未登录时读取返回空列表、写操作 fail-closed；商品详情页未登录添加购物车时跳转登录页；删除 ActionButtons 中未接入界面的死 add-to-cart helper。未运行构建或测试，留待最终验证。
- 已修复（client/profile）：未读通知数查询改用 AuthContext 当前 userId，不再使用 `DEFAULT_USER_ID`；资料页移除 `any` 和无效路由断言；优惠券数量并入用户统计 ViewModel，修复原先只更新未使用状态、资料卡始终显示 0 的问题。
- 已修复（client/customer service）：`useConversation` 移除 `DEFAULT_USER_ID` 和无认证原生 fetch，改用 AuthContext 当前 userId 与带 Bearer token 的 `apiClient`；未登录时不读取或创建会话，发送消息使用当前用户 ID，关闭/评价请求也经过认证客户端。
- 已清理（client config）：购物车、会话、资料和收藏流程均已改用 AuthContext 当前用户；移除不再使用的 `DEFAULT_USER_ID` 导出、`EXPO_PUBLIC_DEFAULT_USER_ID` 环境变量和 README 说明。
- 已修复（client/passkey demo）：Passkey 注册不再使用固定 `DEMO_USER.id=1001`，改用 AuthContext 当前登录用户 ID/昵称；支付授权示例不再提示“订单已提交”，改为明确说明仅完成演示验证、不创建真实订单，并补充中英文文案。未运行构建或测试，留待最终验证。
- 问题（HIGH，client）：其他 TSX/TS 文件仍有解释性注释；需继续扫描并清理，同时拆分 `AuthContext.tsx` 剩余较长函数。当前 `AuthContext.tsx` 已降至 207 行，认证请求与会话操作位于 `contexts/auth/authSession.ts`，未发现解释性注释。
  - 已继续拆分：验证码发送和密码重置请求移入 `contexts/auth/authSession.ts`，`AuthContext` 直接委托调用；文件降至 189 行，移除重复 API 与错误处理导入。剩余全量 TSX/TS 注释扫描仍待完成。
- 已清理（client comments）：移除分类页空激活样式和对应注释，以及 HomeContainer、i18n、HapticTab、useInfiniteScroll、TabBarBackground 和 tabs layout 中的解释性注释；保留原有行为。
- 已清理（client/passkey）：Passkey 组件移除状态 `any`，动作按钮图标名改为 `IconSymbol` 类型；按钮补充 role/label/disabled 状态，注册输入框补充无障碍标签。
  - 已继续清理 `passkey-demo.tsx`：流程图标名改为 `IconSymbol` 类型，页面颜色 props 使用 `Colors.light` 推导类型，移除该页面剩余 `any`/`as never`。
- 已修复（client/API contract）：新增 `adapters/orderAdapter.ts`，将后端订单详情 `{ order: OrderDO, items: OrderItemDO[] }` 运行时校验并映射为客户端详情 ViewModel，明确映射订单状态、订单号、商品图片/单价/数量、金额和时间；详情、取消、确认收货、客服会话、退款历史及退款提交改走带 SecureStore Bearer token 拦截器的 `apiClient`，移除订单详情/退款页硬编码 `DEFAULT_USER_ID` 和无认证 `fetch`；评价页改用 AuthContext 当前用户 ID，底部评价入口携带真实商品信息。未运行构建或测试，按约定留待最后验证。
- 已修复（trade/client）：用户订单列表改为返回 `{ order, items }`，一次分页查询订单后按订单 ID 批量查询商品明细并分组，避免逐订单 N+1 查询；按 `CREATED/PENDING_PAYMENT`、`PAID`、`SHIPPED`、`DELIVERED/COMPLETED`、`REFUNDING` 实际状态集合执行筛选，过滤软删除订单并限制分页大小；client 通过带认证的 `apiClient` 请求并复用订单 ViewModel adapter。API envelope 的非成功业务码现在会抛错，避免 HTTP 200 下业务失败仍显示成功。
- 已实现（trade/client order snapshots）：统一 `OrderDO` 与 `tb_order` 的真实列映射，新增 `order_status`、`order_type_code`、`delivery_phone` 并提供幂等 schema 迁移；REST、RPC、GraphQL 创建订单统一使用 `OrderApplicationService`，必须传入当前用户拥有且收件人姓名/电话完整的地址 ID；订单持久化收件人地址快照、配送字段及商品总额、运费、优惠券、积分、总折扣和实付金额；管理员发货可保存物流联系电话并同步新旧状态字段；client adapter 和详情页展示运费、优惠券、积分抵扣、收件地址及物流公司/电话。
  - 测试任务（最终阶段）：覆盖 REST/RPC/GraphQL 地址归属校验、创建时快照持久化、修改用户地址后订单快照不变、金额拆分与实付金额一致、legacy/new status 双向同步、物流联系电话保存，以及客户端订单详情 adapter 映射。
  - 已修复（admin）：`views/normal/login/index.vue` 的密码 placeholder、登录按钮、开发者注册按钮及用户名/密码校验文案全部改为 i18n，补齐中英文 locale；移除未使用背景图导入与解释性注释，并确保 loading 状态通过 finally 复位。
- 已修复（admin）：`router/guard.ts` 的区块链功能禁用提示改为中英文 i18n，并移除该文件的解释性注释。
- 已修复（admin）：`views/ai-shopping/index.vue` 的配置、索引重建、Provider 测试、搜索日志标签及状态文案改为中英文 i18n；移除该页面的分区解释性注释。
- 已修复（finance）：四个现金管理仓储已从 `ConcurrentHashMap` 替换为 MyBatis Mapper 持久化；资金计划读取时加载明细，现金流预测读取时加载预测项并重新计算流入/流出/期末余额；DO 与 schema 补齐资金计划汇总字段、明细实际金额和预测置信度类型。
- 已修复（finance）：创建资金计划时同步聚合明细并更新父记录，避免计划总额长期为零。
- 已实现（finance）：银行对账明细新增 MyBatis DO/Mapper/仓储持久化；创建对账单时校验明细金额、日期范围与分类，未显式指定状态时按银行金额/账面金额自动标记 MATCHED/PENDING；读取对账单时加载明细，删除主单由外键级联删除明细。
- 已补齐（finance schema）：`schema.sql` 增加 `cash_plan`、`cash_plan_line`、`bank_reconciliation`、`cash_flow_forecast`、`cash_flow_forecast_item` 五张缺失表及外键/查询索引，字段按现有 MyBatis DO 定义对齐。
- 已补齐（finance schema/security）：增加 `cash_transfer` 表及银行账户外键/索引；创建人与审批人改为使用 gateway 注入的 `X-User-Id`，前端不再提交伪造的 `1/Admin` 审批身份。
- 已实现（admin）：`views/cash/transfer/index.vue` 新增银行账户选择、转入/转出账户、金额、类型、用途和备注表单，调用 `createCashTransferAPI`，使用服务端可信创建人信息并在成功后刷新列表；增加详情查看、状态筛选、操作反馈与中英文 i18n。
- 已实现（admin）：`views/cash/plan/index.vue` 新增资金计划创建、草稿编辑、详情查看及可增删明细；计划类型/期间下拉选项与后端枚举保持一致，计划明细支持分类、流入/流出、金额和日期。
- 已修复（finance/admin）：草稿资金计划编辑现可回显并替换全部明细；服务端在事务内校验明细、重算流入/流出/净额并持久化，编辑不再仅更新计划头信息。
- 已修复（finance/admin）：资金计划期间改为动态字符串编码，不再受固定枚举年份限制；支持年度 `FYyyyy`、季度 `Qn_yyyy`、月度 `Myyyy_MM` 和 ISO 周 `Wyyyy_WW`。管理端按计划类型动态生成期间选项，服务端校验编码、ISO 周有效性以及起止日期必须精确匹配期间。
- 已实现（admin）：`views/cash/forecast/index.vue` 新增预测日期、预测区间、币种、期初余额及可增删预测明细表单；明细支持分类、流入/流出、金额、预计日期和置信度；列表支持查看完整预测及明细详情。
- 已实现（admin）：`views/cash/reconciliation/index.vue` 新增银行账户选择、对账日期区间、银行余额、账面余额和备注表单；服务端从可信 `X-User-Id` 记录创建人，并从银行账户数据读取名称。列表状态筛选、操作反馈、状态标签和列标题已统一中英文 i18n，加载/提交/审批/删除均提供失败反馈；列表可展开查看持久化的逐笔对账明细、匹配状态与差额。
- 已实现（admin）：`views/cash/account/index.vue` 新增银行账户表单与创建流程，调用已有 `createBankAccountAPI`，包含必填校验、成功后刷新列表，并将账户操作反馈、状态和表单文案改为中英文 i18n；gateway 对 `/finance-service/api/cash/**` 增加 ADMIN-only 限制，并在 finance `schema.sql` 补充此前缺失的 `bank_account` 表与查询索引。
  - 问题（HIGH，admin）：`apps/backstage-admin/src` 仍有大量解释性注释及非 i18n 用户文案，违反 DEVELOPMENT.md:102；已拆分一批超限页面，仍需继续扫描全量 TS/Vue 源文件并清理剩余注释和硬编码文案。
- 已清理（admin）：移除 API 模块、stores、utils 及部分首页/商品/SMS 视图中的纯说明性单行注释；保留 ESLint/TypeScript 指令和样式中解释无障碍/对比度约束的必要注释。剩余 Vue/TS 源文件继续扫描。
- 已完成（admin/i18n）：首页品牌推荐和新品/热销商品管理页面的用户可见中文文案改为 `vue-i18n`，补齐中英文翻译；同时补充列表加载、添加、排序、推荐状态更新、删除失败提示，并修复热销商品列表 loading 状态未在请求失败时复位的问题。
- 已完成（admin/i18n）：BI 销售分析、财务分析和总览页面的表格列标题、空数据提示改用 `vue-i18n`，补齐中英文 `date`、`metric`、`noData` 文案。
- 已修复（admin/ums）：菜单列表表格列此前错误使用 `label="{{ ... }}"`，改为 Vue 动态 `:label` 绑定；菜单显隐更新失败会刷新列表并提示，删除确认取消不再误报失败，补齐中英文错误文案及未翻译菜单标题回退。
- 已完成（admin/i18n）：管理员列表、编辑/新增表单、启用状态和角色分配弹窗全部改为中英文 i18n；补齐加载、更新、删除、保存和角色分配失败反馈，并区分用户取消与真实请求失败。
- 已完成（admin/i18n）：AI 路线优化页面的状态、优化类型、筛选项、表格、创建弹窗及所有成功/失败提示改为中英文 i18n；状态和优化类型选项使用 computed，支持运行时切换语言。
- 已完成（admin/i18n）：生产订单、工位、工位资源绑定工作流的所有用户可见文案及状态/优先级/类型值改为中英文 i18n；拆分订单、工位、绑定三组 loading 状态，修复请求失败时 loading 未复位，并补齐各类操作的错误反馈与确认取消处理。
- 已完成（admin/asset）：资产处置页面用户文案和状态/类型/方式选项改为中英文 i18n；修复原分页控件仅改变页码却始终显示全量数据的问题，改为基于已加载列表的客户端分页；加载、创建、审批和驳回失败均有用户提示。
- 已完成（admin/asset）：资产盘点页面统计卡片、筛选、表格、创建表单、状态/结果和确认操作改为中英文 i18n；修复分页切换后重新请求同一份全量数据的问题，改为客户端分页；加载统计、资产列表、盘点列表、创建和确认失败均有用户提示，并修正表单校验异步回调未被正确等待的问题。
- 已完成（admin/asset）：资产卡片页面统计、筛选、表格、资产新增/编辑/转移表单、状态/类别/折旧方式和操作提示改为中英文 i18n；修复全量列表分页无效的问题并改为客户端分页；补齐加载/删除/保存/转移错误反馈、Promise 表单校验和删除取消处理；同时修复页面重复 `<script setup>` 标签导致的 SFC 语法错误。 已删除无引用的旧版 `useAssetCard.ts`，仅保留页面实际使用的 `useAssetCardManagement.ts`。
- 已完成（admin/asset）：折旧页面统计、期间筛选、表格、折旧方式/状态及生成弹窗改为中英文 i18n；修复分页控件每次翻页都重新请求相同全量数据的问题，改为客户端分页；补齐统计、列表和生成失败反馈，金额格式跟随当前 locale。 同步将库存分析和生产分析页面的空数据提示接入 `bi.noData`。
  - 已重构（admin）：将 1,492 行 `src/router/index.ts` 的 47 条动态路由按业务域拆分为 6 个模块，主入口仅保留静态路由、动态路由聚合与 Router 实例，保持原路由顺序。
  - 已重构（admin）：拆分 payment、cash/plan、warehouse、asset/card、reporting、settlement、recommendation、blockchain/wallet 与 Pms ProductAttrDetail 页面状态逻辑至独立 composables，页面和 composable 均控制在 500 行以内；移除仅显示提示的 KYC 查看占位操作，报表导出文件名改为中英文 i18n，数字格式使用当前 locale。
- 已修复（admin/project）：项目列表的“查看”操作改为调用现有 `getProjectById` 并展示完整只读详情，不再弹出提示占位；项目列表/删除/提交失败均提供错误反馈，确认取消不误报失败；项目页面表格、表单、校验、状态及详情文案全部接入中英文 i18n。
- 已重构（admin/finance）：将财务总览状态与 API 操作抽取至 `useFinanceDashboard.ts`，页面从 582 行降至 314 行；移除 `any` 状态与响应断言，补齐标准成本/成本差异/财务比率响应类型；并行加载改为逐项保留成功结果、对失败项统一提示，账户冻结/解冻/关闭不再裸 `.then()`；财务总览表格、表单、枚举状态和操作反馈接入中英文 i18n。
- 已清理（client/admin）：移除一批 API、工具、客户端基础设施和 30 余个管理端 Vue 页面中的解释性注释；保留 ESLint/TypeScript 等功能性指令。MES 人员工时与排程详情页不再静默吞掉加载/操作异常，确认取消与实际失败分开处理，并移除状态映射中的 `any`。该项仍需继续扫描未覆盖源文件和硬编码文案。
- 已清理（client/admin）：移除没有调用方且只返回网络状态的 `useCachedQuery`、仅清零本地计数的伪离线同步队列及其导出，保留真正工作的 React Query 持久化 Provider；删除商品属性编辑器的调试日志；登录页不再输出错误对象或无效表单参数到控制台，认证错误继续由统一 HTTP 拦截器向用户反馈。
- 已修复（client/logistics）：物流页不再将分享/拨打按钮实现为 `console.log`；运单号改为系统分享面板，联系电话调用系统拨号器，并补齐失败反馈和按钮无障碍标签；物流数据改用 SecureStore Bearer token 拦截器的 `apiClient`，移除无认证的直接 `fetch` 与 `any` 响应映射，增加运行时响应结构校验。后端物流查询增加订单归属校验并删除固定顺丰单号/轨迹/电话；由于订单模型尚未持久化物流信息，接口明确返回 `available=false`，客户端显示“暂未接入”，不再将空字段或静态假数据伪装为真实物流信息。
- 已修复（admin/PMS）：商品分类页移除无后端接口的“转移商品”空操作，修正显示状态更新误传导航状态的问题，并补齐加载/修改/删除失败反馈及中英文文案；品牌页的商品入口改为跳转到按品牌 ID 筛选的商品列表，删除无接口支持且显示固定虚假数量的评价入口；商品列表移除无实现的查看/审核详情/日志及分类转移动作，批量操作改为等待 API 完成后再刷新，失败时显示反馈。

- 已修复（client/orders/checkout）：订单列表取消、付款、确认收货、退款按钮接入真实动作，不再是无事件占位；订单列表和详情共用取消/收货确认逻辑；卡片、导航、标签、图片和操作按钮补齐可访问标签/角色/状态。购物车空态“去逛逛”可返回首页，数量/选择/移除/结算控件补齐无障碍标签，未选择商品时禁用结算，并移除 checkout 路由的 `as any`。
- 已修复（client/checkout）：checkout 从 AuthContext 读取当前 userId，不再使用 `DEFAULT_USER_ID`；创建订单、地址、支付参数、支付验证、订单详情和购买推荐记录均使用当前用户；支持从订单列表/详情进入既有订单付款，不再重复创建订单，并在既有订单付款时隐藏地址和优惠券编辑。订单加载/映射 helper 独立拆分，controller 与 helper 分离，controller 为 415 行、helper 为 117 行。
  - 已完成（cash admin）：银行账户、资金调拨、银行对账、现金流预测均已实现新增流程；资金计划已实现新增、草稿头字段编辑和详情查看。
  - 已实现（cash admin）：资金调拨仅允许 DRAFT 状态编辑；编辑时重新校验来源/目标账户均为 ACTIVE、账户不能相同、币种必须一致及金额/用途有效，审批后不允许修改。
- 已实现（cash admin）：银行对账仅允许 DRAFT 状态编辑；编辑时重新校验活跃银行账户、对账区间、余额和逐笔明细，替换明细与更新主单在同一事务内完成；提交审批后不可修改。
- 已实现（finance/admin）：现金流预测采用不可变版本快照；编辑创建新版本并保留旧版本，版本记录包含版本组、版本号和前序版本 ID；仅允许从最新版本创建下一版，明细随新版本独立保存；管理端支持从历史版本派生新版本及查看版本历史。
  - 银行账户 ACTIVE/FROZEN 资料编辑、资金调拨 DRAFT 编辑、银行对账 DRAFT 编辑及资金计划草稿明细编辑已实现。
  - 建议：拆分超限文件与函数、删除死组件、清除解释性注释、用户可见文案统一走 i18n、实现或移除未实现动作、阈值与端口配置化、显式初始化拦截器。

- [ ] 补齐两个客户端的响应式与可访问性缺口。
  - 已完成（client）：登录与重置密码页所有按钮/输入框补 `accessibilityRole`/`accessibilityLabel`/`accessibilityState`，并把剩余硬编码中文改为 i18n；浅色主题 primary/secondary/textSecondary/fontColorLight 调至 WCAG AA（≥4.5:1），新增对比度回归测试；client jest 14 suites/126 tests、`tsc` 通过。（c64cc720）
  - 已修复（client）：搜索页的返回、输入框、清空关键词、图片搜索、搜索提交、纠错操作、历史清理、AI 匹配卡片、历史/热门词条和商品卡片均补充语义化 accessibilityRole/Label/State；新增中英文搜索无障碍文案。
- 已补齐（client/a11y）：优惠券、收藏、地址列表/编辑、订单评价/退款、注册、设置、扫码、品牌列表/详情等页面的返回按钮补充按钮角色和本地化标签；分类页商品卡片、排序/价格排序、分类筛选及选项补充语义标签与选中状态；客户服务会话列表及聊天输入/发送/关闭控件补充无障碍标签。订单列表/详情与空购物车入口已由后续订单页面重构同步补齐。
- 已修复（client/settings）：设置页用户可见文案和退出确认全部接入中英文 i18n；菜单入口补充可访问标签，非交互信息不再显示误导性箭头；移除仅修改本地状态的假消息推送开关及只弹成功提示、实际不清理缓存的占位操作。
- 已修复（client/coupons）：修复优惠券页返回按钮引用未定义 `t` 导致的编译错误；状态筛选、状态文案、空态及加载失败反馈接入中英文 i18n；筛选按钮暴露 selected 状态；删除没有对应 UI 入口的领取优惠券状态和死代码。未运行构建或测试，留待最终验证。
- 已修复（client/scanner/a11y）：扫码页停止扫描、开始扫描和相册选择控件补齐本地化 accessibilityLabel；扫描状态提示、结果弹窗、相机权限提示及页面文案全部接入中英文 i18n。未运行构建或测试，留待最终验证。
- 已补齐（client/a11y）：地址编辑、注册和退款表单的输入框补充本地化 accessibilityLabel；闪购结算提交按钮声明 button 角色及 disabled/busy 状态；个人资料页移除没有事件处理的头像编辑按钮，返回/保存标签改用本地化文案。
- 已修复（client/chat）：WebSocket 事件数据由 `any` 改为 `unknown` 并做运行时结构校验，连接组件卸载或 session 切换时清除重连/心跳定时器、关闭旧 socket，忽略过期回调，避免离开聊天页后后台持续重连。
- 已修复（client）：个人资料保存改用带认证拦截器和 gateway 服务前缀的 `apiClient`，移除直接 fetch 路径；资料页与钱包页返回/保存控件补充无障碍角色、标签和状态，钱包未实现的快捷操作改为非交互展示，避免无响应按钮。
- 已修复（client）：首页品牌与商品网格接入 `useResponsive`，窄屏保持两列，宽屏扩展为四列并按可用宽度计算卡片尺寸；首页搜索、扫码、通知、品牌、限时购和商品入口补充无障碍角色与标签，中英文 locale 增加扫码/通知文案。
- 已补齐（client/a11y）：商品详情页底部的加入购物车、立即购买、秒杀购买按钮增加可访问性标签；收藏按钮暴露 selected 状态；个人中心订单快捷入口和查看全部按钮增加 role/label；未接入会员开通页面的 VIP CTA 明确标记为 disabled，避免读屏用户误认为可操作。
- 已补齐（client/a11y）：订单商品行增加按钮语义、商品名称标签和图片替代文本；评价按钮增加按钮语义及中英文标签。
- 已修复（client/profile）：个人中心头部此前接收但未渲染头像，现显示用户头像并为昵称设置标题语义；订单区标题增加 header 语义，移除 ProfileHeader 未使用的颜色依赖。
- 已补齐（client/a11y）：SKU 选项、退款原因/类型、支付方式使用 radio 语义和 selected 状态；地址选择、商品信息跳转、相关商品、优惠券选择/清除、凭证图片增删、Passkey 重试和退款记录关闭按钮增加可访问标签，装饰性图片/遮罩不再重复进入读屏焦点。
- 已修复（client/home）：首页广告位根据后端 `link` 字段跳转站内路由或打开外部链接；无链接广告保持静态展示；无交互行为的分类图标改为普通 View，并移除从未传入回调的“查看更多”死按钮。
- 已完成（client/wallet）：钱包页标题、积分/成长值/佣金余额、快捷项、资产明细和加载失败提示改为中英文 i18n；返回按钮增加无障碍语义，快捷项明确保持静态展示（当前没有充值/提现/交易记录路由），避免呈现为无响应按钮。
- 已完成（client/profile）：个人资料编辑页标题、头像替代文本、昵称/邮箱字段、保存状态和加载/保存提示改为中英文 i18n；昵称输入框和返回/保存操作具备可访问标签与状态。
- 已完成（client/flash）：闪购确认页标题、订单摘要、数量/单价/应付金额、登录提醒、下单失败提示和提交按钮改为中英文 i18n；提交按钮增加可访问名称及 submitting 状态。
- 已完成（client/auth）：找回密码页的密码不一致校验、重置成功/失败提示和确认按钮改为中英文 i18n；移除硬编码中文及英文 OK 文案。
- 已修复（client/auth）：登录页尚未接入处理器的微信/Apple 图标不再伪装成可点击按钮，改为带中英文不可用说明的静态标识；注册入口增加 link 语义和可访问名称。
- 遗留（HIGH，client）：其他 TSX 文件的 a11y 标注仍稀疏；尚无溢出/横竖屏视口测试。
  - 已完成：admin 9 处无 `alt` 的 `<img>` 全部补齐（装饰性图标用 `alt=""`，商品/凭证/广告图用 i18n `imageAlt.*` key，中英文 locale 已补）；vue-tsc 0 错误、vitest 12 files/59 tests 全通过。（e49a6beb）
  - 已完成：`styles/breakpoints.scss` 新增 `$breakpoint-dialog` + `@mixin dialog-compact`，4 个 RMA dialog 的硬编码 768px media query 统一改为 `@include bp.dialog-compact`（sass 编译输出不变）。（7da84f14）
  - 问题（MEDIUM，admin）：a11y/视觉门禁只覆盖 `/login` 一个路由、`e2e/quality.spec.ts:8` 固定 1024 宽度。
  - 建议：补齐交互元素标签/角色/状态、把对比度调到 AA、扩展门禁到已登录页面与 640px、统一断点来源并加视口测试。

- [x] 让 `apps/backstage-admin` 的 API 客户端与 DEVELOPMENT.md 第 3 节保持一致（开发完成）。
  - 已完成：把前缀映射与最长前缀解析抽到独立模块 `src/utils/servicePrefixMap.ts`，测试改为直接导入真实映射并覆盖模板 URL；删除无后端接口且无调用方的死函数 `getTransactionByTxHashAPI`；现金管理 API 的创建/更新 payload 已从 `any` 改为按后端 Command DTO 定义的显式 TypeScript 类型。
  - 已修复：前缀匹配增加路径段边界并忽略 query/hash，避免 `/api/supplierX` 错误命中 `/api/supplier`；API 错误兜底文案接入 i18n，重新登录确认取消不再产生未处理 Promise rejection；README 与 `.env.example` 中的映射文件路径已修正。
  - 历史验证：admin vitest 56/56、`vue-tsc` 通过，测试耗时 3.7 秒。（e5ea5cf4）
  - 测试任务（LOW）：尚未加入使用真实 gateway 路由表的端到端集成测试，当前断言停在前端解析层。
  - 建议：如需进一步验收，增加 Testcontainers/compose 下经网关的路由冒烟；将可复现的完整测试日志作为证据。

- [x] 统一本地工厂单档部署的端口、环境变量与 compose 口径。
  - 已完成：`cs.ts` WS 默认端口改为 10081；`VITE_WS_HOST/VITE_WS_PORT` 登记到 admin `.env.example` 与 `env.d.ts`；删除 compose 重复 `restart`；InfluxDB healthcheck 改探 8086/health；`.env.example` 补 `KAFKA_PORT1/KAFKA_PORT2`。
  - 已决策并实现：Compose 不支持 `SERVER_PORT_OFFSET` 算术偏移，容器内 Gateway 端口固定为 10081，通过 `GATEWAY_HOST_PORT` 单独覆盖宿主机映射；脚本直接启动 Java 进程时继续使用 `SERVER_PORT_OFFSET`。两种部署口径在 README 与 `.env.example` 中明确区分。

### 2. 需环境 / 权限

- [ ] 重新启用 `apps/client` 的 e2e 套件并修复其配置。
  - 问题（BLOCKING）：`apps/client/e2e/app.spec.ts:30-327` 约 35 个用例依赖页面对象中的大量 `testID`，但生产代码全局仅有 3 个（`app/(tabs)/index.tsx:39,185,202`），套件实际无法通过；只有 `smoke.spec.ts`/`visual.spec.ts` 用到现有 ID。
  - 已完成：`mock-gateway.js` 与 `e2e/README.md` 统一为 `MOCK_GATEWAY_HOST/PORT`，默认绑定改为 `0.0.0.0`（真机/模拟器可达），README 补充 `adb reverse` 的 127.0.0.1 与 LAN IP 两种场景。（b4a999bf）
  - 遗留（HIGH）：无 CI 执行；`e2e/visual.spec.ts:15` 声称设备矩阵，但 `detox.config.js:38-47` 只有一个 Android 配置，`visual-baselines` 只有 `home.png`。
  - 建议：补齐稳定 testID 或重写套件并跑通全量、提交通过日志；增加 Detox CI 或修正"设备矩阵"表述。

### 3. 需决策 + 环境

- [x] 修复 `apps/client` 的鉴权 token 存储。
  - 已完成：`tokenStorage.ts` 使用 `expo-secure-store`（iOS Keychain / Android Keystore）；TTL 由 `EXPO_PUBLIC_TOKEN_TTL_MS` 配置（默认 24h），`getToken()` 纯读取，过期清理使用显式 `purgeExpiredToken()`；client jest 13 suites/124 tests、`tsc` 通过。（43430812）
  - 已完成：`api/generated.ts` 的 OpenAPI `Configuration` 通过异步 `pre` middleware 自动从 SecureStore 读取 token 并注入 `Authorization: Bearer ...`；SSO/手机号登录先暂存 token，再请求需要网关注入 `X-User-Id` 的 `/sso/info`，资料读取失败时清除暂存 token。自定义 `apiClient` 的拦截器在应用根布局显式初始化。
  - 后续独立决策：若需要 Web 端避免 JavaScript 读取 token 的 XSS 风险，应单独设计 gateway 支持的 HttpOnly cookie 会话；这不阻塞当前移动端 SecureStore token 流程。

- [ ] 落地 FRONTEND_PRICEPLES 的视觉与五维质量门禁。
  - 问题（HIGH）：`apps/client/test/quality-gate.test.ts` 只断言 `quality.config.ts` 中的常量值，不扫描文件/函数规模、不会执行 a11y、响应式、视觉或性能测试；因此 `yarn test:quality` 虽通过，不能构成五维质量门禁。现有视觉基线仍仅 home 单屏/单 Android 配置。
  - 建议：使 CI 实际执行多视口视觉回归、axe、布局溢出检查、性能采样及文件/函数静态分析，并让任务在这些真实检查均通过后结案。

- [ ] 撤销已泄露的 classic PAT 并从 git 历史中清除（已撤销、历史保留，接受风险）。
  - 说明：PAT 已确认撤销（历史记录 revocation 401），用户决定不重写历史、接受残留风险；撤销证据单独留档，不在此回写 token。
  - 问题（HIGH）：泄露的 PAT 仍可从对象库取回（`git show 3c07b882:package.json` 仍含完整 `ghp_...`），该提交仍在 master，历史清除未完成。
  - 建议：如授权重写则 `git filter-repo`/BFG 重写并协调强推、用失败模式 gitleaks 全历史校验；否则本项以"已撤销、历史保留（接受风险）"结案，不再追踪历史清除。

- [ ] 验证 Zookeeper + gateway + 数字孪生 WebSocket 身份链路。
  - 已修复：明确采用管理端普通 JWT，不再要求不存在的“数字孪生专用账号”；浏览器仅在 WebSocket upgrade 时通过 query token 传递 JWT，gateway 校验后移除 query token、生成共享 HMAC internal token 并注入可信用户上下文；factory handshake 校验 internal token 与 userId，并只允许 ADMIN/MANAGER；gateway RBAC 同步限制 `/factory-service/ws/**`。
  - 已修复：internal-token 不再使用公共硬编码密钥；gateway/factory Compose 要求注入相同的 `INTERNAL_TOKEN_SECRET`。
  - 遗留（HIGH）：仍未做真实 Zookeeper 发现与 `lb:ws://factory-service` 路由的端到端验证；当前测试仅覆盖 mock/手工构造的过滤器与握手拦截器。
  - 遗留（MEDIUM）：旧 `FaultTolerantZookeeperDiscoveryClient` 实现已移除，需清理或重写其过时测试；当前没有 Zookeeper 故障降级实现。
  - 建议：在最终验证阶段增加 Zookeeper + gateway + factory-service 的 Compose/Testcontainers 真链路冒烟，并验证失效 token、普通 USER、ADMIN/MANAGER 的握手行为。

- [ ] 补齐服务端事件 payload 并让前端无需回查。
  - 已完成：发布端 `publishToKafka` 统一经 `DigitalTwinEventPayload.of()` 注入 eventId/eventType/timestamp；消费端 12 个 listener 同时监听带/不带 `digital-twin.` 前缀的 topic 并归一化分发，广播改为结构化 payload（补齐 eventId/`eventType`/timestamp），补 2 个消费端 + 1 个发布端断言测试。
  - 已完成：`EventType` 增加事件类型到 payload 类的映射；`KafkaEventConsumer` 按 `eventType` 反序列化为具体子类、移除无检查强转，畸形/未知类型抛 `EventDeserializationException`，新增 4 项 sdk 测试；全量 server 编译通过。（13414491）
  - 已修复：`ALERT_CREATED` Kafka payload 复用完整领域告警字段（alertId/code/device/workshop/level/type/title/description/status/occurredAt/createdAt）；`PRODUCTION_OUTPUT_UPDATED` Kafka payload 与 WebSocket 共用完整 lineCode/output/stats 数据，前端可直接消费而无需回查。
  - 已修复（admin WebSocket）：`useDigitalTwinEvents` 在手动断开或组件卸载后不再自动重连；连接中/已连接时阻止重复建连，并忽略旧 socket 的生命周期回调，避免重复连接与卸载后后台重连。代码已合并，自动化验证留待最终测试阶段。
  - 已修复（Kafka 消费重试）：`DigitalTwinKafkaConsumer` 不再吞掉处理异常；事件 payload 统一校验为 JSON object，库存异常检测和预测处理失败会向 Spring Kafka 传播；将 DLT handler 移入包含 `@RetryableTopic` 的 listener 类，确保失败消息在 3 次尝试后进入对应 DLT topic，并记录原 topic、错误和 payload。
- 已修复（事件身份与日志）：移除无效的 `isDuplicate` 判断（它并未实现去重，且 Kafka offset 提交本身不等于业务副作用幂等）；事件优先使用 messageId/id/eventId，其次使用 deviceCode+timestamp，缺失时生成基于原始 payload 的确定性 UUID，并将稳定 eventId 广播给 WebSocket；消费与 DLT 日志不再输出完整事件正文，只记录 eventId/topic 或 payload hash/长度。持久化去重与 DLT 自动回放仍未实现，不将当前方案描述为 exactly-once。
- 已修复（event-sdk）：`BaseEvent` 增加 Jackson any-setter/any-getter，将未定义为专用 DTO 的事件字段保存在 `additionalProperties`，避免反序列化时因 `ignoreUnknown` 丢失业务 payload；保留原七参数构造器并修复 SuperBuilder 默认 eventId/timestamp/version。
- 已修复（event-sdk）：`KafkaEventConsumer` 不再通过线程池异步执行 handler；改为在 Kafka listener 线程同步调用，使 handler 异常能够传播到 Kafka container 的错误处理链，而不是提交 offset 后在 Future 中丢失。
- 已实现（event-sdk）：通用 `KafkaEventConsumer` 增加 3 次有界消费尝试、指数退避和同类 listener 的 DLT handler；DLT 日志仅记录 topic、错误和 payload hash，避免将事件正文中的用户数据写入日志。
- 遗留（MEDIUM）：65 种事件仍只有 5 个专用 payload 类；其余事件通过 `BaseEvent.additionalProperties` 保留动态字段，尚未获得编译期 schema 校验；前端仅处理 2 类事件、其余仍 GET 回查；`apps/client` 无事件消费者。后续按事件契约逐类补 DTO，并为客户端确定实际需要订阅的事件范围；Kafka 重试/DLT 真实 broker 行为留待最终集成验证。


### 4. 区块链 devnet 联调（Linux/WSL 环境下处理，待测试币）

> 环境探测结论（2026-11-27）：Windows 原生缺 Solana/Anchor CLI 与 SBF 工具，必须在 WSL 中操作；> WSL 已具备 solana-cli 3.1.10、anchor-cli 1.0.0、cargo-build-sbf 3.1.10（platform-tools v1.52），
> devnet RPC 与 npm registry 可达，`anchor build` 已成功产出 `.so` 与 IDL（项目在 `/mnt/c` 首次编译约 6 分钟）。
> 程序 ID 已同步为部署 keypair 的 `FiSvBZn8sSV3r8xC6PcEC59D8oBeDUj2sdS9Jdppq9oW`。

- [ ] 获取 devnet 测试 SOL：钱包 `3VgtrtoRzGPquNgt37RcQ8menVB3hGQTMxrLmSUx7yEE`。RPC `requestAirdrop` 已关闭（410）、旧 faucet 域名 TLS 不通、第三方 faucet 也走已关闭的 RPC，只能人工在 `https://faucet.solana.com` 完成 captcha 领取，或提供已充值的 devnet 钱包。
- [ ] 用部署 keypair 把 `solana_contract` 部署到 devnet，确认程序地址与后端 `blockchain.solana.program-id` 一致。
- [ ] 开启 `BLOCKCHAIN_SOLANA_ENABLED=true` 做链上冒烟：Token/NFT/SFT 创建与管理、商品上架/购买/下架、活动参与/领奖/Merkle 根、佣金关系与分佣、优惠券、treasury initialize/deposit/withdraw。
- [ ] 核对链上结果与 DB 写入、PDA 推导、Keccak Merkle 证明的一致性，记录差异与遗留问题。
- [ ] 联调结束后将开关恢复默认关闭，并更新本节状态。

### 5. 审计通过项的遗留改进（从原已完成项拆出）

- [ ] 补齐 demo profile 自足性。
  - 问题（MEDIUM）：仅记录新增配置，未提供从干净环境启动 demo profile 的自动化验收；当前 TODO 无法证明导入链及依赖服务在该 profile 下可用。
  - 建议：加入独立 profile 上下文测试或 compose 冒烟，并验证配置导入、端口和必要依赖。

- [x] 处理休眠的 demo 种子 SQL。
  - 已删除 `factory-service/src/main/resources/db/data.sql`：全仓库无脚本引用或 `spring.sql.init.data-locations` 配置，该文件与 `@Profile("demo")` 的 `DigitalTwinDevDataInitializer` 重复，且 INSERT 不具备幂等性，手工误执行会污染共享数据库。演示数据唯一入口保留为受 `demo` profile 保护的应用初始化器；其幂等/隔离行为的数据库验证仍留在最终测试阶段。

- [x] 真机数据自动注册设备（开发完成）。
  - 已修复异常处理：`ensureDeviceRegistered` 失败时抛出包含设备/Topic 上下文且保留 cause 的异常，不再继续写入未完成设备注册的遥测；非法 JSON payload 不再落库为空 metrics 记录，而是抛出带原始解析异常的参数错误；命令发布失败保留 PENDING 状态并记录完整异常堆栈。
- 已完成：`ScadaDomainServiceImpl` 已从 `mes.domain.service.scada` 移至 `mes.application.scada`，测试源码同步迁移，避免将 Spring `@Service`/`ObjectProvider` 和 Jackson 实现直接放在 domain 包。设备注册与 payload 解析的异常吞没也已修复。
- 已完成：`ScadaDomainServiceImpl` 已移除 Spring `ObjectProvider` 与 Jackson 依赖，改用 `Optional<TelemetryStore>`、`Optional<CommandPublisher>` 和应用层 `DeviceRegistrationPort`/`TelemetryPayloadParser`；新增 Jackson payload parser 与按 `DeviceRepository` Bean 条件注册的数字孪生设备注册适配器。应用服务测试源码已同步改为 mock 端口，未执行测试。
  - 已修复：遥测入库入口统一校验设备编码与 topic；JSON payload 解析只将明确的 `IllegalArgumentException` 映射为 400，不再把解析器意外运行时异常伪装成客户端参数错误；JSON null/非对象 payload 明确拒绝。设备自动注册失败使用独立 `DeviceRegistrationException`，SCADA 控制器将其映射为 503，避免把数据库/注册基础设施故障错误映射为 409。
  - 已修复：设备自动注册仅在数据库唯一键冲突时重新查询并将并发创建视为幂等成功；其他持久化异常不再通过“重新查询到设备已存在”而被吞掉，保留原始 cause。`devices.device_code` 已有数据库唯一约束。
  - 已实现：`DigitalTwinDeviceRegistrationAdapter` 对 Spring `TransientDataAccessException` 最多重试 3 次，退避 100ms/200ms；仅重试瞬时数据库异常，唯一键并发冲突通过按设备编码重新查询实现幂等成功，其他异常立即失败并保留 cause；等待期间线程被中断时恢复中断标记并终止注册。测试任务：补充新设备注册、已有 DEMO/REAL 设备处理、并发重复注册及瞬时异常重试测试。

- [x] 修复异常吞噬（开发完成）。
  - 已修复（gateway）：API Key 验证 Dubbo RPC 不可用时不再返回 null 并伪装成 401 凭据错误，改为 HTTP 503；明确区分服务不可用与 API Key/Secret 无效。
  - 已修复（gateway）：CategoryClient 和 InventoryClient 的 Dubbo 查询失败不再返回空 map/list/connection 伪装成无数据，改为抛出带原始 cause 的 `BusinessException(SYSTEM_ERROR)`，与 UserClient、OrderClient、ProductClient 的错误传播行为保持一致。
  - 已修复（common/data-pipeline）：LogQueryService 在 RocksDB 打开、查询或统计失败时不再返回空列表/零统计，启用功能后初始化失败会直接终止启动；LineageRepository 的节点/边/列血缘读写和 JSON 序列化/反序列化失败不再吞异常或返回空数据，统一保留原始 cause 并向调用方抛出。
  - 已修复：demo profile 的数字孪生种子初始化不再捕获异常后跳过步骤；每个初始化步骤失败时抛出带步骤名称和原始 cause 的 `IllegalStateException`，使 CommandLineRunner 启动失败并保留完整异常链。
- 已补齐：demo 种子初始化为车间、产线、设备、告警四个步骤记录开始/完成/失败日志和耗时；失败日志保留完整堆栈，且仍 fail-fast 终止启动。
  - 已完成设计评估：demo seed 只应对明确的瞬时数据库异常重试；命令服务步骤可能包含多次持久化和事件发布，整步盲目重试可能重复发布事件或覆盖已存在数据。当前保留非瞬时异常 fail-fast 并终止 demo 启动，避免在部分初始化后继续提供不完整演示环境；待把各步骤改成可重复执行且明确区分 DEMO/REAL 数据后，再在持久化边界增加有界瞬时重试。测试任务：现有 `DigitalTwinDevDataInitializerTest` 仍断言异常被吞掉并继续启动，与当前 fail-fast 实现相反；在最终测试阶段修正测试契约并补充瞬时/非瞬时异常分类测试。

- [x] 领域层去框架依赖。
  - 已完成：`ScadaDomainServiceImpl` 已迁移至 application 层，使用 `Optional<TelemetryStore>`/`Optional<CommandPublisher>` 与 `DeviceRegistrationPort`/`TelemetryPayloadParser`；Jackson 和 DeviceRepository 仅留在 infrastructure adapter，应用服务不再直接依赖 Spring `ObjectProvider` 或 Jackson。
  - 已完成：`ScadaDomainServiceImpl` 的 dashboard metrics、设备状态汇总、Andon 告警汇总和生产统计查询拆分为职责单一的查询/聚合/映射方法，保持原有筛选和统计口径。
- 已修复：全局 SCADA Dashboard 不再只查询 ONLINE 设备，改为统计全部设备状态；指定 workshop 时，待处理 Andon 与工单计数也限定在该车间。Andon 告警设备关联优先按设备编码查询，并兼容数字 ID，避免把设备编码直接 `Long.parseLong()` 导致整个告警列表失败。
- 已完成：`dispatchCommand()` 将持久化登记与 MQTT 发布处理拆分，发布器不可用/返回 false/抛异常时均保持 PENDING，成功接受后才更新为 SENT。
  - 已完成：`ScadaDomainServiceImpl` 当前业务方法均保持短小；payload parser 的 `IllegalArgumentException` 才映射为客户端参数错误，意外运行时异常继续向上传播；设备注册失败使用独立异常并映射为 503，避免伪装成客户端冲突。SCADA 应用服务与领域实体/仓储端口分层，框架和 Jackson 依赖位于应用/基础设施边界；自动化回归仍留待最终测试阶段。

- [ ] 消除重复 bean（仅剩测试验证）。
  - 问题（MEDIUM）：有 `ApplicationContextRunner` 测试，但未证明完整生产上下文中不存在同类型的自动装配冲突，且任务关联改动仍引入 framework-aware domain service。
  - 测试任务：补启用/禁用组合的完整生产应用上下文测试，证明不存在同类型自动装配冲突；领域层端口化已完成，剩余不属于开发缺口。

- [x] 日志降噪与能力建模（开发完成，运行时验证归入最终测试阶段）。
  - 已修复：MQTT telemetry 消息处理日志现在保留异常对象与完整堆栈；MQTT subscriber 连接失败不再吞掉异常，连接失败时关闭并清空 client；`TelemetrySourceIngestService` 对已显式启用的 source 启动失败改为 fail-fast，避免日志显示失败却继续将服务标记为正常启动。
- 已修复：MQTT command publisher 连接失败现在清理半初始化 client 并向上抛出异常；`MqttTelemetryService` 仅在底层 client 确认已连接后才缓存 connected 状态，发布失败日志保留完整堆栈，断开时即使 client 已离线也会执行 close。
- 已修复：`MqttTelemetrySource.handleMessage()` 将 JSON/归一化错误与下游 consumer 错误分开记录，保留完整异常堆栈；无 consumer 时明确告警；单个 point 的 consumer 异常不再阻断同一消息中的后续 point。`TelemetryNormalizer` 修复命名 topic segment 提取逻辑，并将格式错误的 timestamp 从静默回退当前时间改为明确拒绝。
- 已修复：`TelemetryRecordRepositoryImpl` 读取损坏的 telemetry metrics JSON 时不再返回空列表，写入序列化失败时也不再持久化 `[]` 伪装成功；两条路径均抛出包含记录/设备上下文且保留原始 cause 的 `IllegalStateException`，避免静默丢失遥测数据。
- 已重构：`MqttTelemetrySource` 将消息解析、分发和单点消费拆分为独立短方法，移除无必要的解释性注释；`MqttTelemetrySubscriber` 明确使用 UTF-8 解码 MQTT payload，避免依赖运行环境默认字符集。
- 已修复（MQTT reconnect）：subscriber 增加连接丢失日志，并在 Paho 自动重连完成后重新订阅全部 topic filter，兼容 clean session 导致的订阅丢失；connect 被重复调用时复用现有 client，避免重复创建连接。
- 已实现：新增 `mes_scada_telemetry_failure` 持久化失败事件表；MQTT JSON/归一化失败、无有效 telemetry point、无 consumer、单点下游入库失败均保存原始 payload、失败阶段、错误信息，单点消费失败额外保存规范化 point。新增管理端查询 OPEN 失败记录及管理员标记已处理的接口，限制查询最多 200 条；失败记录写入失败时向 MQTT 回调抛出异常，不再静默丢弃。
- 遗留（HIGH）：已为 telemetry point 增加稳定 eventId：优先由设备 payload 的 `eventId` 与 point key 生成；未提供 eventId 时使用设备时间戳、topic、设备编码和 point 内容生成。缺少 eventId 且缺少 timestamp 的 MQTT payload 被拒绝，避免无法区分重复投递。SQL 增加 event_id 部分唯一索引；重复事件返回原记录并校验内容一致，SQL 成功而 Influx 写入失败时可用同一 eventId 重放并写回原时间点。Influx 写入精度与 PostgreSQL timestamp 统一为微秒；启用 MQTT 时强制注入持久化 failure recorder，缺失时不允许消息被 ACK；pointPayload 序列化自动注册 Java Time 模块，确保失败点可供后续重放。已实现管理员手动重放 OPEN 失败记录，支持按规范化 point 或原始 MQTT payload 重放，成功后标记 RESOLVED；失败保持 OPEN，依赖 eventId 幂等保障可重复尝试。已实现有界指数退避自动重试：仅对数据库资源/瞬时访问、网络 I/O、SQL transient 和 timeout 异常重试，默认最多 3 次，间隔 250ms 起步、上限 2s；参数可由 `TELEMETRY_RETRY_MAX_ATTEMPTS`、`TELEMETRY_RETRY_INITIAL_DELAY_MS`、`TELEMETRY_RETRY_MAX_DELAY_MS` 覆盖。非瞬时异常直接持久化 OPEN 失败记录。Paho MQTT subscriber 已启用 manual ACK，只有消息处理或失败事件持久化成功后才调用 `messageArrivedComplete`；回调失败时不确认消息。新增 `mqtt.clean-session`、`mqtt.client.id`、`mqtt.persistence-dir` 配置；选择 `clean-session=false` 时必须显式配置稳定 client ID，并使用文件持久化。数字孪生 Compose overlay 已默认设置 `MQTT_CLEAN_SESSION=false`、稳定 `MQTT_CLIENT_ID` 和持久化目录 `/server/factory/mqtt`，该目录位于 `factory_service_data` 命名卷；Mosquitto broker 的持久化数据由 `mqtt_data` 命名卷保存。其他部署必须自行提供稳定且唯一的 client ID、持久化目录卷挂载和 broker 持久化配置；QoS 0 消息不具备 broker ACK 语义。
  - 已完成：不可解析消息、无有效 point、无 consumer 和单点下游失败按 `NORMALIZATION`、`NO_CONSUMER`、`INGESTION` 阶段写入 `mes_scada_telemetry_failure`，由该表承担应用级持久失败队列与管理员重放，不另设 broker DLT。MQTT QoS 1 消息仅在正常处理成功或失败记录持久化成功后 ACK；失败记录无法写入时不 ACK，由 broker 重投。瞬时数据库/网络异常先执行有界指数退避，耗尽后写入 OPEN 失败记录；数据校验与事件 ID 冲突不重试。测试任务：验证各失败阶段分类、重试上限、OPEN 重放、失败表写入失败时不 ACK，以及重复 eventId 不产生重复 SQL/Influx 数据。

- [ ] InfluxDB 安全与可测（实现已完成，仅剩测试验证）。
  - 已修复：`InfluxTelemetryStore.queryRange()` 对空范围、相等或反向范围，以及空设备编码进行拒绝；时间按现有 UTC 约定转换。
  - 已修复：Docker Compose 实际使用 InfluxDB OSS 2.7，而 InfluxDB Java 客户端的 Flux `params` 参数化查询目前仅支持 InfluxDB Cloud。已移除不兼容的 `Query.params` 调用，改用 Flux 字符串字面量转义处理 bucket、设备编码和时间值；同时转义反斜杠、双引号、换行、回车、制表符及 Flux 字符串插值起始符，避免将外部输入拼成可执行 Flux 语句。
  - 测试任务：补充特殊字符/注入字符串、UTC 时区和时间边界自动化测试，并在 InfluxDB OSS 2.7 环境执行真实查询验证；实现层不再有待开发项。

- [ ] 数字影子状态与死代码。
  - 已修复：新增 `mes_scada_device_command` 建表定义及增量 SQL，字段与 `ScadaDeviceCommandDO` 对齐，增加 commandCode 唯一约束及设备/状态查询索引；此前 DO 已引用该表，但仓库 schema 与迁移目录均缺少建表语句。
  - 已实现：SCADA 命令增加 `publish_attempts`、`last_publish_attempt_at`、`last_publish_error` 持久化字段；MQTT 发布返回失败或抛出异常时，命令保持 PENDING 并保存尝试次数、时间和错误原因；MQTT publish 异常不再降级为无原因的 false。更新了增量迁移、初始化 schema、领域实体与持久化映射。
  - 设计约束：暂不自动重发。当前设备侧尚未证明会按 `commandCode` 去重；在设备端幂等协议落地前自动重试可能导致 START/STOP/SET_PARAMETER 等命令重复执行。
- 遗留（HIGH）：已补齐服务端 protocolVersion=1 命令 envelope（含稳定 `commandCode`）与 `/command/ack` QoS 1 消费；ACK 按 commandCode + equipmentCode 校验，重复同结果 ACK 幂等，冲突 ACK 不覆盖终态，发布端等待 broker QoS 1 PUBACK 后才标记 SENT，发布状态更新使用条件 SQL 避免迟到 ACK 被 SENT 覆盖。已记录设备端协议：持久化 commandCode、重复命令返回原 ACK、不重复执行、先持久化结果再发布 ACK。遗留：设备固件/边缘网关尚未实现或验证该协议；在真实设备完成幂等确认前不启用命令自动重试、DLQ 或人工重放。
  - 测试任务：模拟 ACK 在 publish 返回前到达、重复相同 ACK、冲突 ACK、设备编码不匹配、QoS 1 未确认重投，以及设备端持久化 commandCode 后重复收到命令不重复执行；真实设备/边缘网关联调通过前，不关闭本项。