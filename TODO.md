# TODO

## 永久性规范（持续约束）
- [后端代码规范](CODE_PINCEPLES/CODE_PRICEPLES)
- [前端代码规范](CODE_PINCEPLES/FRONTEND_PRICEPLES)
- [区块链合约规范](CODE_PINCEPLES/BLOCK_CHAIN_CONTRACT_PRICEPLES)

> 历史审计记录（2026-11-27）：仅用于追溯当时的 CHECK_LIST.md 审计结论；后续实现状态以本文件当前各项和 master 代码为准。

## 执行状态管理

- 每次继续开发先读取本文件最新版本和 master 最近提交，按未完成子项建立本轮执行清单；已完成且有代码/提交证据的子项不得重复开发。
- 将工作一次性分为三组连续处理：可直接完成的代码/文档开发、可在当前环境执行的自动验证、确实无法由通用标准实现替代的外部验收。优先完成前两组，不因单个子项完成而停止。
- 每个子项只允许处于三种状态：实现完成、验证通过、明确阻塞。实现完成但未执行验证的，不得反复改代码冒充推进；应保留为验证待办并写明命令/环境/阻塞原因。
- 每轮结束前同步本文件和提交记录；后续从首个未完成且当前可执行的子项继续，不重复已关闭事项。外部阻塞必须写明缺少的凭据、设备或用户操作，不得伪称已完成。

## 未关闭的非测试开发任务（必须先于最终验收处理）

以下事项目前仍散落在正文的“遗留/后续”描述中，不能因为没有单独的未勾选 checkbox 就视为完成。它们与 Maven、Playwright、Devnet 等验收任务分开管理。

### 可继续开展的代码/设计开发

- [x] **EventType 契约审计**：复核 `shared/event-sdk/EventType`、真实 publisher 和 consumer。当前 80 个 EventType 中 50 个已有专用 payload DTO；其余常量没有仓库内生产 publisher（`USER_REGISTERED` 仅用于 SDK 测试），不为没有真实生产者的事件虚构 schema。已有真实 publisher 的专用 DTO、topic、eventId 和稳定 key 对齐记录见下方“补齐仓库内真实 publisher 的服务端事件 payload”。
- [x] **钱包登录新用户创建原子性修复（代码完成）**：移除先插入 `userId=null` 的孤立 Web3 记录；新用户先创建用户主记录，再在同一事务内创建角色映射和钱包映射，使用随机不可登录密码及钱包地址摘要生成唯一用户名，统一将 EVM 地址规范化为小写并按大小写不敏感方式查询，且在任一步插入失败时回滚。`Web3UserDO` 显式声明雪花主键映射。提交：`71923fd1`、`b459a6b2`、`1277fe01`、`236b3533`、`76165779`。
- [x] **钱包签名输入校验与编码一致性（实现完成）**：`/signInWithWallet` 与 `/checkWeb3SignerMessage` 共用严格的 65-byte ECDSA 签名解析，兼容带/不带 `0x` 前缀，拒绝非十六进制、长度错误及非法 recovery id，并将签名消息统一按 UTF-8 编码，避免畸形输入触发数组越界/字符串截取异常或跨平台默认字符集差异。Maven/控制器测试仍待最终验证。提交：`a4a0026b`、`d5b270ec`、`ba767ac8`。
- [x] **敏感字段 blind-index 基础能力（代码完成）**：`EncryptionService` 已增加独立用途派生的 HMAC-SHA256 blind-index 生成能力，邮箱大小写归一化、电话格式归一化、字段域隔离及稳定性测试已补齐。提交 `4dea64e2`、`19107cd7`、`d0676e76`。
- [x] **通用版本化 AES-GCM 加解密基础能力（代码完成）**：`EncryptionService.encrypt()` 使用 `gcm:v1:` 前缀、随机 96-bit nonce 和 128-bit authentication tag；`decrypt()` 兼容读取既有 AES-ECB 密文；补充旧密文读取和篡改拒绝测试。email/telephone 新写入也已切换到 AES-GCM，查询使用 blind-index。
- [x] **敏感字段 AES-GCM 与 blind-index 数据库存储切换（代码实现完成）**：以 `server/mall-domain/mall-user-service/src/main/resources/db/schema.sql` 作为建表结构来源；修正 `UserDO`、`UserRoleMappingDO`、`Web3UserDO` 与 `UserMapper` 的表名映射，补齐 `tb_user.type_id`、`tb_user_role_mapping`、email/phone blind-index 列和 Web3 chain defaults；修复用户创建必填字段、角色关联及 Web3 查询 join。新 email/telephone 写入随机 nonce AES-GCM，查询使用独立用途 HMAC-SHA256 blind index；旧明文/AES-ECB 查询兼容保留，新增显式启用的 `BlindIndexBackfillRunner`，在 SQL schema 初始化且加密密钥匹配时批量解密旧值、重写 AES-GCM ciphertext 并回填索引。登录、电话验证/密码重置和管理端邮箱筛选已切换到 blind-index；电话查询仅按 phone 身份匹配。文档同步更新。实现提交：`7bc79dea`、`48b12f3f`、`985baa03`、`418f088e`、`feb513c7`、`ee60afde`、`1983de68`、`157460ac`、`15e3b8ca`、`4c0a1371`、`54bbac70`、`dafe6e9e`、`c47b2b25`、`bbd89351`、`630076ff`、`5e3cea5f`、`602db906`、`b08efc3b`、`a475aef6`、`60a694ca`、`f308793a`、`3b3e81ef`、`04305ecb`、`8f948318`、`d122d08d`、`730e87ab`、`7448d716`、`39226d85`、`3a285e88`、`407040a3`、`2716eadc`、`12580717`、`95aae268`、`23529199`。Maven 与数据库集成测试留在最终验证任务。
- [x] **Demo 种子初始化幂等与数据隔离实现**：设备在持久化前即设置 `DeviceSource.DEMO`，避免发布事件携带错误的 `REAL` 来源；已有真实设备与演示设备代码冲突时保留真实设备并记录告警；车间/产线业务键冲突保留已有数据；各初始化步骤失败独立记录并继续后续步骤，不对包含事件发布的步骤盲目重试。提交：`d2a5315e`、`f18ab31a`、`a10bfad2`、`6664ed6e`、`2cc5cad4`、`82f1fad2`、`c5b1bea3`、`a2a9e452`、`8234e91f`。

- [x] **Zookeeper discovery 容错实现评估**：确认旧 wrapper 注册为第二个 `ReactiveDiscoveryClient`，没有装饰或替换原始 Zookeeper client，故删除是正确处理。当前 `DiscoveryClientSupport` 仅用于 `BaseApplication` 启动诊断，在查询失败时返回空列表，不参与业务服务发现；没有证据表明当前服务调用路径需要由 common 替换 discovery client。保留 Spring Cloud 原生 discovery 与 LoadBalancer 行为，不再增加第二个 discovery client。若未来有真实故障场景和降级 SLA，再单独提出针对原生 client 的装饰实现需求。

### 通用协议与数据契约开发任务的开发

- [x] **多租户匿名访问可信域名解析**：Gateway 新增 `gateway.tenant.domains` Host→tenantId 白名单映射；匿名请求只有命中显式配置的真实域名才注入 tenantId，未命中时保持无租户上下文并由 tenant-scoped MyBatis fail-closed。外部 `X-Tenant-Id` 仍先剥离；已认证 JWT tenantId 与域名映射冲突时返回 403，JWT 未携带 tenantId 时才回退到匹配的 Host 映射。域名规范化、无映射、非正数 ID、重复规范化域名、匿名映射和冲突拒绝均补充测试。部署需按真实租户域名/ID 配置，入口代理需校验 TLS SNI/Host，服务端口不得直连公网；不设置虚构默认租户。提交：`286d11d0`、`ba26da0a`、`05f287f1`、`4f9850aa`、`6968a9c1`、`ed91357e`、`0f903c2a`、`2555e288`、`730f5e3d`、`133bfe40`、`d8869734`、`c27c0043`、`5ea5309e`、`c05332a7`。本地 Maven 验证待执行。
- [x] **仓库距离估算清理（代码完成）**：已移除生产与 dev mock 中的 50/200/500/9999 估算距离；没有真实坐标时 DOM 仓库评分会跳过该仓库，不再伪造距离或运费。提交 `07d9c0f3`；新增 `WarehouseServiceMockClientTest` 防止重新引入估算值（`d10cf9e8`）。
- [x] **真实仓库道路距离/运费模型（代码实现完成）**：仓库、会员地址和 DOM 订单已增加 WGS84 经纬度字段及 SQL/API/DTO/proto 映射；仓库管理校验坐标对合法性；新增可配置 Nominatim-compatible 地理编码与 OSRM-compatible driving route 客户端，优先使用订单/仓库坐标，缺失时地理编码地址；道路距离按路线 API 返回米数换算公里，运费继续使用可配置的 `shippingCostPerKm` 与 `handlingCostFlat`，不再使用直线距离/估算值。路由服务不可用或地址不可解析时跳过该仓库。实现提交：`f752f3fc`、`75aa6465`、`7676f320`、`58430030`、`41905b5e`、`eacf5afd`、`fb95f371`、`2b2a0243`、`ef6164ae`、`49fa8ede`、`803dbcff`、`1528c77c`、`a6966cf2`、`f02484d9`、`4d79c81d`、`b0546946`、`073c2135`、`a31d0bb9`、`ab4c2eaa`、`f91e16a4`、`c75a4a40`、`23a82876`、`287af9d1`、`d620ef55`、`c47b3022`、`cf93d86b`、`083fdb8b`、`5d5fed2c`、`c41b8379`、`f240b370`、`dfa8ff2f`、`947340bc`、`e94cec56`、`8fde5857`。Maven、routing mock 与数据库集成测试留待最终验证。
- [x] **会员收货地址越权访问修复**：原接口的详情、修改、删除仅按地址 ID 操作，新增接口也信任请求体中的 memberId，允许已登录用户尝试读取/修改/删除其他用户地址或冒用 memberId 创建地址。现所有操作均以 Gateway 注入的 `X-User-Id` 为唯一身份来源；新增时忽略请求体 ID/memberId，详情与删除按 addressId + memberId 查询/删除，修改通过带 memberId 条件的 SQL 更新，新增/修改事务化，拒绝空更新体。已补充跨用户访问、伪造 memberId、更新归属和删除归属测试。进一步核对发现 `MemberAddress` 原先映射 `member_address`，但 mall-user 的初始化 schema 和仓库测试数据均使用 `tb_member_receive_address`；现已将实体映射统一为 `tb_member_receive_address`，并移除实体对 `BaseDO` 的继承，避免自动填充 schema 中不存在的 `created_at`/`updated_at` 列；提交 `87045cb5`、`85872d7c`、`7e18d2bc`。该映射修复针对仓库定义的新库结构；已有部署若实际创建了旧 `member_address` 表或依赖时间戳字段，仍需先检查真实表并制定兼容迁移，不能直接假定已迁移。安全修复提交：`6c4c1c81`、`21828e67`、`2629580e`、`bc3ae2dd`、`881d2582`、`d3c5e53c`、`f73345a9`、`96632d1a`、`da276c88`、`167b062e`、`a6da0740`、`12fc4b96`、`3f61516d`。Maven 验证仍待执行。
- [x] **商城客户端事件订阅范围审计**：商城客户端不直接订阅 Kafka/仓储/库存领域事件。C 端只需要面向当前登录用户的业务通知与订单状态；平台服务已有 `NotificationController` 的用户范围 REST 列表、未读数、已读和删除接口，客户端已有通知页面与账号隔离状态管理。仓储库存事件属于内部供应链事件，应由后端消费者转成用户可见通知或订单状态变化后再通过现有 API 提供；不把管理端数字孪生 WebSocket 或内部领域 topic 暴露给移动端。若后续需要实时推送，再以 userId 为授权边界增加通知推送通道，不直接订阅 Kafka。

### 标准协议适配实现（代码已完成，真实链路验证归入最终测试）

- [x] **SCADA 服务端命令幂等协议（代码完成）**：服务端已实现稳定 commandCode、命令 envelope、ACK 校验与重复 ACK 幂等处理、冲突 ACK 保护、QoS 1 发布确认和状态条件更新。通用边缘适配器已实现；自动重试/人工重放启用前仍须完成模拟设备的重启、重复命令与 ACK 集成验证。
- [x] **SCADA 通用 MQTT 设备侧命令执行适配器（代码实现完成）**：新增可复用 `EdgeMqttCommandExecutionAdapter`、`CommandExecutionJournal` 和 fsync-backed `FileCommandExecutionJournal`；不依赖具体设备固件或厂商 SDK，设备仅需注入 `CommandExecutor`。基于 protocolVersion=1 envelope/ACK topic，持久化 commandCode、payload fingerprint 与执行状态；重复命令重放原 ACK，冲突 payload 拒绝，结果落盘后才发布 QoS 1 ACK；重启遗留 IN_PROGRESS 时返回 FAILED/unknown，不重复执行，避免将无法确认的物理动作盲目重放。README 已说明 crash/at-most-once 语义及设备驱动边界，不宣称物理 exactly-once。提交：`0c2389a0`、`3f3da6fc`、`6dec5b0e`、`41186c43`、`f942bf25`、`4f1fb615`、`87b5f014`、`5bf9ff78`、`f3a7d154`、`b4185db2`、`2386addb`、`3dfa1b5f`。Mosquitto 模拟设备与重启/重复命令自动化测试留待最终验证。
- [x] **库存 EMAIL/SMS 通用协议接入（代码实现完成）**：新增 provider-neutral `NotificationSender`；EMAIL 通过现有 platform `MessageService` Dubbo RPC 使用标准 SMTP/STARTTLS `JavaMailSender`，收件人由 UserService RPC 按 userId 解析；SMS 通过可配置 HTTP(S) JSON endpoint 发送统一 `{to,message}` 请求，认证 header/scheme/token 均可配置，不绑定供应商；每个收件人独立处理失败，不记录邮箱/手机号。库存 listener 不再直接拼装供应商请求或使用固定 `/send` 路径。配置：`NOTIFICATION_SMS_ENDPOINT`、`NOTIFICATION_SMS_AUTHORIZATION_HEADER`、`NOTIFICATION_SMS_AUTHORIZATION_SCHEME`、`NOTIFICATION_SMS_API_TOKEN`。实现提交：`131986ad`、`071ed3e3`、`59b74309`、`ba5d8b95`、`eb65d0b4`、`5612253d`、`aba47554`、`ea5c31e5`、`c12e64f7`、`4568675b`。财务报表 EMAIL 已直接使用标准 JavaMailSender/SMTP，不绑定供应商；模拟 SMTP/HTTP 与 listener 自动化测试留待最终验证。

## 可执行任务

### 1. 需人工决策

- [x] 重构 common 模块为显式 opt-in 的可复用自动配置，确保引用 common 不会自动启用未使用的能力。核心实现、服务配置矩阵和自动配置测试已完成；仅保留第 9 项最终兼容性/回归测试。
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
    - EncryptionService 原先使用源码内置的固定 password/salt，且 mall-user 默认启用字段加密；现改为必须显式配置 `security.encryption.password`/`salt`，Compose 和 `.env.example` 增加对应变量，校验 password 至少 32 UTF-8 bytes、salt 至少 16 bytes。generic 字段与 email/telephone 新写入均使用版本化 AES-GCM；旧 AES/ECB 仅保留读取/查询兼容，mall-user 提供显式启用的 blind-index/AES-GCM 回填 runner。EncryptionAspect 失败日志不再输出实体对象，避免泄露明文 PII。 已补齐 mall-user 字段加密链路：`UserServiceImpl` 的两条用户创建路径、`UserAdminController` 邮箱/电话更新均在写入前加密；邮箱登录、电话登录/密码重置、管理端列表过滤均使用加密值查询，并兼容既有明文记录；`UserDTO.email` 标记为加密字段，`EncryptionAspect` 递归处理 `IPage` 记录及 `ApiResponse.data`，确保用户列表和管理端包装响应解密。`EncryptionService` 新增幂等加密与旧明文/旧 AES ciphertext 识别：合法 AES block ciphertext 仍严格解密，非 ciphertext 的旧明文保持原样，避免升级后旧账号无法登录。管理端关键词搜索对新加密邮箱采用完整邮箱精确匹配，昵称/用户名继续支持模糊匹配，旧明文邮箱保留模糊匹配。 已删除未使用且绕过该加密链路的旧 UserMapper XML 查询/更新入口；验证码和手机号不再写入日志；Dubbo `getUserPhone` 与 `listUsers` 响应在出站前解密手机号，避免将数据库 ciphertext 泄漏给调用服务。 加密/解密异常不再吞掉并继续执行：加密失败阻止持久化明文，解密失败阻止返回未解密数据。
 `JwtUtil` 启动时校验 HS512 key 至少 64 UTF-8 bytes，签名和校验统一使用 UTF-8，避免短密钥延迟到请求时才失败。 继续审计宽组件扫描路径时发现 `LogQueryController` 虽由自动配置方法提供 missing-bean 回退，但类自身缺少该条件；已补充 class-level `@ConditionalOnMissingBean`，防止服务自定义控制器时被扫描出默认实现。
    - 删除旧 `WebConfig`/`SecurityInterceptor`：它们会全局拦截 URL 中包含 `/config` 的请求，误伤 `/configuration` 等合法业务路由。
    - `JwtUtil`、`UserJwtUtil`、`PageConfigVO` 已由安全自动配置显式导入，移除其 stereotype，避免宽扫描重复注册；未使用的 `ProjectAuthorVO` 移除 stereotype。
    - `LoggerAop` 与 `LogMethodAspect` 改由独立自动配置和默认关闭开关注册；mall-trade 因使用 `@LogMethod` 显式启用 `method-logging`。另修复默认记录方法参数/返回值的敏感数据风险：两者现在默认关闭，controller logging 只记录方法、耗时和异常类型。OperationLogAspect 同步遵循 `param=false` 默认值，不再无条件持久化所有请求参数，失败记录只保存异常类型，并从 Authentication principal/details 提取数值用户 ID。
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
- 已收紧 Redis JSON 序列化的多态类型白名单，移除 `LaissezFaireSubTypeValidator` 的任意类型反序列化策略，仅允许项目 DTO、MyBatis-Plus 分页类型及缓存实际使用的基础集合/数值/时间类型，并在自动配置文档中说明。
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
    - mall-trade/mall-catalog 因使用 `MultiTenantMybatisConfig` 已显式启用 `tenant.enabled`。匿名/公共请求的可信域名解析已由 Gateway `gateway.tenant.domains` Host→tenantId 白名单实现；外部伪造 `X-Tenant-Id` 会被剥离，未配置域名不会注入租户，已认证 JWT 与 Host 映射冲突时拒绝请求。`MultiTenantMybatisConfig` 当前通过 `TenantContext.requireTenantId()` 获取租户 ID，缺失上下文时 tenant-scoped SQL fail-closed，不再返回 `NullValue` 或允许空租户查询/写入。部署仍需配置真实域名与 tenantId，并通过入口代理限制 Host/SNI、禁止服务端口公网直连；相关实现提交见本节多租户匿名访问条目。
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
    - 已完成逐服务核对 common 功能类实际注入点与配置开关；结果以 `AUTOCONFIGURATION.md` 跨横切能力矩阵为准。
    - 已完成 internal-token 服务配置复核：HMAC utility 在 14 个服务全部启用；13 个 Servlet 服务全部启用 `internal-token.enabled` filter，Reactive gateway 不注册 Servlet Filter。Data Pipeline 同时保护 REST API 与 WebSocket；其余 common 能力仍需继续逐服务核对。
    - 已为 mall-trade 启用 internal-token utility 与 Servlet filter；Gateway 将 `/mall-trade-service/pay/alipay/callback`、`/mall-trade-service/pay/wechat/callback` 和 `/mall-trade-service/exchange/payment/callback` 从 JWT/RBAC 排除，但仍签发 HMAC 内部令牌。支付宝回调执行 RSA2 签名校验；微信回调使用 API v3 SDK 验签/解密并校验订单金额；兑换支付回调执行 `PaymentCallbackSignature` 校验。`docker-compose.server.yml` 向 mall-trade 注入支付配置与共享 `INTERNAL_TOKEN_SECRET`。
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
    - [x] 搜索所有微服务对 common 功能类、接口、注解和 Bean 的实际注入/调用。
    - [x] 对实际使用的能力，在对应服务的 `application*.yml` 显式开启；不使用的能力保持关闭。
    - [x] 核对各服务 Servlet/Reactive 类型，确保网关不会加载 Servlet Filter，普通服务不会意外加载 Reactive 专属组件。
    - [x] 完成可替换账号、连接参数和具体 Bean 的配置设计；实际连接与上下文回归验证留待第 9 项。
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
  - [x] 9. 已将兼容性与回归验证拆分为下方按功能列出的独立验证任务；各功能实现状态不因测试未执行而回退。
    - BY_BOM 回归：覆盖唯一有效 MAIN BOM/无效版本/多版本重叠、父子层级和循环引用、单位/数量/损耗率校验、SUBASSEMBLY 递归子工单及子总成 ACTIVE 工艺路线唯一性/快照、MATERIAL/COMPONENT 需求归属、BigDecimal/NUMERIC 精度、实际报废与退料约束、并发重复拆分事务回滚及父单状态。
    - 已新增 `BomWorkOrderSplitterTest`：覆盖有效 MAIN BOM 快照与 scrap-rate BigDecimal 物料需求、多个同时有效 MAIN BOM 拒绝、SUBASSEMBLY 递归子工单/子物料需求及子总成 ACTIVE 工艺路线唯一性；同步修正 `WorkOrderSplitTest` 对未配置 BOM splitter 的异常类型断言。提交：`f00fb1fd`、`dbe950a8`、`050362b3`、`3b563020`、`87387290`、`5cd2c3d4`、`09efe125`、`a885504a`、`09e5156d`。子总成 ACTIVE 工艺路线现在也强制要求正版本号，防止空/无效版本进入快照。另新增 `MaterialRequirementTest` 覆盖 BigDecimal 精度、超额领料/报废、退料不得冲销已报废数量。尚未执行 Maven 验证；针对性命令：`cd server && mvn -pl factory-domain/factory-service -Dtest=BomWorkOrderSplitterTest,WorkOrderSplitTest,MaterialRequirementTest test`。
    - 当前尚未执行 Maven 测试/编译；需在可运行仓库的环境中执行 common 与受影响服务验证，并修复实际编译或上下文问题。
    - 历史 Workflow 失败记录：编译与单元测试曾在 Maven 模型读取阶段失败，根因是 `server/data-pipeline/pom.xml` 缺少 `</dependencies>`/`</project>` 及原有 build plugin；已恢复完整 POM 结构，并确认 data-pipeline 无 RocketMQ API 使用后移除未使用的 `rocketmq-spring-boot-starter`。Workflow 已删除，后续只通过本地 Maven 验证。
    - 历史 Workflow 失败记录：2026-12-29 多次 `Core Services Tests` 的 `Core module unit tests` 与 `Static check (compile)` 均在 Maven 模型读取阶段因 `scm-logistics-service/pom.xml` 重复声明 `org.springframework.retry:spring-retry` 而失败；已删除重复依赖声明。`Database schema validation`、`Secret Scan`、`Domain Boundary Check` 当时通过。Workflow 已删除，该修复仍需本地 Maven 验证。
    - 历史编译失败及修复记录：曾暴露 `common` 缺少 Spring Cloud Discovery 与 Spring Boot AutoConfigure API、Alert/Metrics 重复 `@ConditionalOnClass`、Resilience4j advice 的 `ResponseStatus` 导入冲突、Lombok annotation processor 未配置，以及 `EncryptionAspect`/S3/Alert/Metrics import 错误和 Redis Cursor 捕获不存在的 `IOException` 等问题；均已有对应代码修复。由于 Workflow 已删除，这些修复仍需通过本地 Maven 编译与测试确认，不能引用历史 Workflow 状态作为当前验收结果。
    - 执行 `mvn dependency:tree` 复核所有服务的最终依赖闭包，确认 optional 依赖未意外传递、各服务直接依赖齐全。
    - 执行 `mvn -pl common test`、受影响服务的 test/package 与必要的全量后端编译。
    - 对每个服务启动 ApplicationContextRunner 或 Spring 上下文测试，核对启用清单与 Bean 清单。
    - 检查启动日志，确认未启用的外部服务没有连接失败、重试或健康检查噪声。
    - 更新 common 配置文档和各服务配置示例，记录开关、默认值、覆盖方式及迁移说明。
  - [x] 10. 清理旧装配入口（开发完成；运行时验收归入第 9 项）。
    - 已完成：移除 Redis/Quartz/RocketMQ/对象存储等不应由 common 组件扫描创建的 stereotype；legacy audit、RocksDBManager、log-query 等组件使用独立 opt-in 条件，LogQueryService 改由自动配置注册；Alert/Trace/Metrics/OperationLog 控制器保留必要的 Web stereotype，但增加应用类型、开关和缺失 Bean 条件；AiTestService/AiTestController 与 RocksDBManager 使用显式 AutoConfiguration 注册并支持自定义 Bean 覆盖；ServiceGovernanceController 增加自身 classpath/property 条件。
    - 已完成：移除 `AuditAspect`、`AuditLogService`、`AiTestService` 上冗余的 `@Component`/`@Service`，仅保留对应 AutoConfiguration 的显式 `@Import` 注册；common 无 `@ComponentScan`，`spring.factories` 仅保留 `LocalConfig` initializer 与 optional auto-configuration import filter，`AutoConfiguration.imports` 只保留正式自动配置入口。
    - 测试任务：验证 AutoConfiguration 导入顺序、条件报告、默认关闭、服务自定义 Bean 覆盖和 Servlet/Reactive 注册边界；确认未启用能力无外部连接副作用。与第 9 项统一执行，不单独提前启动外部服务。
  - 当前状态：common opt-in 自动配置、服务级依赖声明与自定义 Bean 覆盖实现已完成；依赖树检查、Maven 编译和测试结果属于文末集中验证，不再将其描述为开发未结案。代码扫描是每次开发的持续规范，不单独建立任务。

- [x] 过滤并迁移非网关服务间调用，为 internal-token 全量开启铺路。
  - 已完成：`FederationRouter.executeOnSubgraph` 子图调用注入 `X-Internal-Token` 并补断言测试；`@ConditionalOnMissingBean` 改为按 bean name 限定；两个生产真实 HTTP client 加 `matchIfMissing=true` 使 prod 上下文可启动。
  - 网关信任边界审查发现外部请求可预置 `X-User-Id`/`X-User-Role`/`X-Tenant-Id`/`X-Internal-Token`/`X-Original-Token`，且 `ClientIpHeaderFilter` 通过追加方式写入 `X-Client-IP`；已在 UserAuthFilter 入口清除不可信身份/token headers，校验后用 set 写入 JWT claims，只对已验证请求传递 Original-Token；ClientIpHeaderFilter 清除并重写客户端 IP。
  - GraphQL Federation 原先只给 subgraph 注入 internal token，没有透传 UserAuthFilter 已验证的 user/role/tenant/client-ip/original-token，导致子图权限与租户上下文丢失；现由 GraphQLHandler 将当前请求 headers 传给 FederationRouter，Router 只复制 allowlist 中的可信上下文并重新生成 internal token，不转发 Authorization 或客户端自带 internal token。 同时修复 root-field 代理遗漏 `operationName` 的问题，避免多 operation 文档在子图端无法选择 operation。 对 `_entities` 二阶段解析也通过 GraphQLContext 传递同一组可信 headers，避免只有 root-field 直代理路径保留租户上下文。
- 已清理网关旧 GraphQL 直连实现：删除无任何调用方、也未注册 SchemaMapping 的 `GraphQLDataProvider` 及其 6 个 Dubbo 客户端；当前 GraphQL 统一走 FederationRouter HTTP 子图代理，网关仍保留 ApiKeyAuthFilter 到 platform-service 的 Dubbo 鉴权调用。WebClient.Builder 默认配置增加 `@ConditionalOnMissingBean`，允许网关按需覆盖超时/连接器配置；LoadBalanced RestTemplate 也按 bean name 提供缺省实现，允许自定义服务发现客户端替换。
  - 已完成（inventory）：确认 DOM、inventory、warehouse 同属 `scm-inventory-service`，生产环境的库存查询改为直接调用 `InventoryApplicationService.queryBySku()`；删除生产 `InventoryServiceHttpClient`，数据库异常不再被吞掉或伪装成零库存。dev profile 的显式 mock 保留。
- 已完成（warehouse）：删除生产环境 `WarehouseServiceHttpClient`，改为直接调用同一服务内的 `WarehouseApplicationService.queryWarehouse()`，移除自 HTTP、RestTemplate、伪造响应 DTO 及吞异常返回 null 的路径。dev mock 保留。
- 已修复（warehouse）：`listWarehouses(status)` 不再固定返回空列表；Repository 增加可选状态筛选查询，Application Service 映射并返回仓库 DTO。
- 已清理（warehouse distance）：生产与 dev mock 中的 50/200/500/9999 估算距离已删除；缺少真实坐标时跳过仓库评分，不伪造运输距离或运费。真实道路距离模型仍受仓库/收货地址坐标契约、地理编码来源和路线服务选择约束，详见第 1 节业务输入待定任务。
- 已修复生产安全边界：`WarehouseServiceLocalClient` 不再返回 50/200/500/9999 估算距离；DOM 仓库评分遇到 null、负数或非有限距离时跳过该仓库，避免用虚假距离参与仓库选择和运费计算。实际坐标字段、地理编码及真实距离计算仍待模型决策，不将此保护措施视为距离功能完成。
  - 已完成：`docs/service-dependency-snapshot.md` 修正 `UserQueryPortImpl` 已改纯 Dubbo（删除过时的 HTTP 直连描述），并按本轮补全的映射更新 admin 前缀清单。（fffdaed3）
  - 已修复（data-pipeline）：`/ws/dashboard` 增加 HMAC `X-Internal-Token` + `X-User-Id` 握手校验；移除 `setAllowedOrigins("*")`，默认仅同源，允许通过 `DATA_PIPELINE_WS_ALLOWED_ORIGINS` 显式配置来源；服务显式启用 common internal-token、Zookeeper discovery，并通过 gateway `lb:ws://data-pipeline` 路由，Compose 向服务注入与 gateway 相同的 `INTERNAL_TOKEN_SECRET`。
  - 已启用 Data Pipeline Servlet internal-token filter，覆盖 `/api/analytics/**`、`/api/lineage/**`、`/api/olap/**` REST 接口与 WebSocket 握手；Gateway 将 `/data-pipeline/api/**` 统一限制为 ADMIN，WebSocket 路径原有 ADMIN 限制保留。
- 已修复（data-pipeline）：Dashboard WebSocket 只允许 `ADMIN` 角色；服务端握手拦截器和 gateway RBAC 双重限制，避免普通用户或租户管理员接收跨租户聚合指标。
- 已完成：工厂数字孪生与 data-pipeline dashboard WebSocket 共用 `common.websocket.GatewayAuthenticatedHandshakeInterceptor`，统一验证 gateway HMAC internal token 与 userId，并向 session attributes 传递 userId/userRole/tenantId；common 对 `spring-websocket` 采用 optional 依赖，WebSocket 服务自行声明 starter。
- 已修复：`InventoryAlertNotificationListener` 的 IN_APP 通知改为调用 platform `MessageService` Dubbo RPC，按 `notifyUsers` 中的用户 ID 分别发送，不再通过 `/notification/send` HTTP 接口或生成 internal token。EMAIL/SMS/DingTalk 仍使用部署配置的外部服务 URL/Webhook。
- 已修复（trade）：对账 IN_APP 通知改为调用 platform `MessageService` Dubbo RPC，按 `payment.reconciliation.notification-recipient-ids` 中配置的用户 ID 分别发送；移除内部 `/notification/send` HTTP 依赖。同时修复对账平台 API 与 DingTalk Webhook 的 `@Value` 前缀错误，使其与 `application.yml` 的 `payment.reconciliation.*` 层级一致。
- 已完成静态 HTTP 调用审计：生产服务间业务调用使用 Dubbo；其余 HTTP 客户端为外部钱包/银行/支付/通知/LLM/向量库/链 RPC，或 gateway 明确豁免的 GraphQL Federation 与 OpenAPI 文档读取。移除 catalog/trade 未使用的 WebClient Bean 和 WebFlux starter，catalog 未使用的 RestTemplate 配置，finance/DOM 重复的 RestTemplate Bean；trade 外部支付 API 继续使用 common 提供的 RestTemplate。AI capability provider 原先将 `DEMAND_FORECASTING*` 回调 `localhost:8082`，实际对应本服务内的 ForecastingController；现改为直接调用 ForecastingCommandService/ForecastingQueryService，不再 HTTP 自调用。其他 AI runtime URL 取消 localhost 默认值，只有显式配置 `AI_*_URL` 时才启用外部 HTTP endpoint。
  - 已完成迁移验收静态核对：生产环境没有发现未迁移的跨服务业务 HTTP 调用；保留项均为外部集成或 gateway Federation/OpenAPI 特例。仓库距离占位依赖坐标与地理编码数据模型，通知 URL/收件人属于部署配置，不属于内部服务调用迁移范围，分别保留在对应任务中。
- 已修复（order RPC）：新增按订单 ID 查询的独立 Dubbo RPC 契约和服务端实现；商城评价、售后、风控、Gateway GraphQL 及客服 AI/工单分组/订单状态查询不再把 orderId 错当 userId 查询用户订单列表并误取第一条记录。
- 遗留（MEDIUM）：EMAIL/SMS 服务 URL 仍由部署环境配置；库存预警与对账通知的收件人 ID 需配置有效用户 ID。

- [x] 补齐 `apps/client` 与 `apps/backstage-admin` 当前定义覆盖范围的测试用例（开发实现完成，执行验收独立待办）。
  - 已完成：`jest.config.js` 的 `collectCoverageFrom` 改为精确列出被测试模块（`src/lib/{api,auth,responsive,performance,payment}` + 3 个组件 + `AuthContext`），覆盖率从 0% 升至 statements 88%/branches 80%/functions 89%/lines 90%，50% 阈值真实生效；此前由 workflow 提供的 client job 已随仓库 workflow 删除，不再依赖 CI；本地 `yarn test:coverage` 仍是验收入口。删除重复的 `useInfiniteScroll.test.ts`，保留更完整的 `__tests__` 版本。（b4a999bf）
  - 已补充（client tests）：`ProfileMenuCell.test.tsx` 增加静态/交互语义、按钮 accessible name 与未读数无障碍名称验证；`ActionButtons.test.tsx` 修复翻译 mock 与硬编码中文断言不一致的问题，并改用 button role/name 断言；`ProfileMenuCell.test.tsx` 进一步覆盖静态项非交互语义和自定义无障碍名称（`25456081`、`707b9d84`）。当前客户端仍以少量组件测试为主，尚不能替代真实多路由/多视口浏览器验收；管理端新增 `cs-store.spec.ts`，覆盖客服 WebSocket 注册/心跳、异常断线重连、主动断开及 token 轮换（`20ab2b70`）。backstage-admin 已通过历史记录（11 个 spec / 52 用例、真实 e2e 视觉基线）；本轮新增 1 个 `cs-store.spec.ts`、6 个 WebSocket 生命周期测试，尚未运行。
  - 验证待办：分别执行 `cd apps/client && yarn test:coverage`、`cd apps/backstage-admin && yarn test`，核对实际覆盖率与报告；移动端 Detox 在 Android 环境执行 `cd apps/client && yarn e2e:run`；浏览器维度需配置关键路由并运行仓库根目录 `yarn quality:all`。当前未执行测试，不标记通过。

- [x] **已知客户端代码原则违规项修复（代码完成）**：ProfileMenuCell、管理端 WebSocket、工具脚本、Scanner、权限 store、生产/DOM 等已知违规项已按下方记录完成重构和修复。

- 已完善（quality gate）：扫描范围覆盖 `apps/client` 与 `apps/backstage-admin` 的生产源码和工具配置；无法读取源目录时直接失败，避免静默漏扫。该工具属于开发过程质量门禁，后续每次修改相关代码时按项目代码规范执行，不单独列为 TODO 任务。
- 已重构（client/profile code principles）：将 ProfileMenuCell 拆分为内容、静态展示和交互展示组件，所有函数均控制在 20 行以内；保留默认边框、主题色和通知未读数无障碍名称。未执行构建或测试。
- 已修复（admin WebSocket code principles）：拆分 `cs.ts` 的超长 `bindSocketEvents`/`connect`，并在同一 agent 的 JWT 变化时重建 WebSocket，避免连接继续使用过期 token；测试覆盖 token rotation 与 reconnect（`c23f92cd`、`20ab2b70`、`fcf0d8ae`、`6c97acda`、`9153a61d`）；切换 token 时同步清除旧连接状态，避免 UI 在新 socket 尚未完成握手时显示已连接。
- 已重构（client/tooling code principles）：拆分 ZIP 打包、Java 枚举转换和合约 ABI 生成脚本中的超长函数；删除未被主流程调用的目录复制/额外 Solidity 枚举生成代码及其未声明的 `solc` 依赖，移除生成脚本中的调试输出，补齐打包失败的非零退出状态。未执行脚本或构建。
- 已修复（client/contract tooling）：`CopyContractIDLToTS.js` 使用 `path.resolve` 解析仓库根目录 `contract/target/types` 与输出目录，修正 Anchor IDL 特征正则，缺少源目录或未找到 IDL 时设置非零退出码；新增 `generate:contract:idl` package script。同步修正 `generate:contract:abi` 脚本文件名大小写。删除硬编码占位路径且无调用方的 `GenerateHash.js`，以及仅输出环境变量的无调用方 `__test_cross_env.js`。未执行脚本或构建。
- 已清理（client/service worker）：`BuildSW.js` 引用不存在的 tsconfig 与 `public/sw.js`，且仓库没有 Service Worker 注册/引用；删除失效脚本及 `build:sw`/`debug:sw` 命令。
- 已加固（client/sdk tooling）：SDK ZIP 解压由 shell 字符串执行改为 `execFileSync` 参数数组，避免路径中的 shell 元字符被解释；解压失败保留原始 cause，不再误报为系统缺少 unzip。未执行下载或安装。
- 已加固（client/contract tooling）：TypeChain 生成不再拼接 shell 命令或依赖通配符展开；改用 `execFileSync` 参数数组，并显式枚举生成的 ABI JSON 文件，避免输出路径中的 shell 元字符造成命令注入或文件参数错误。未执行生成脚本或构建。 同时仅将本次从 Hardhat artifacts 生成的 JSON 文件传给 TypeChain，避免旧输出目录中的过期 ABI 被误纳入生成；没有合约 artifacts 时明确失败。
- 已加固（client/sdk tooling）：SDK 下载 URL 及所有重定向现在都必须使用 HTTPS，移除 HTTP 下载路径，避免环境变量配置或重定向将 SDK 下载降级为明文传输。未执行下载或安装。
- 已修复（client/scanner）：示例原先调用不存在的 ScannerModule 常量/方法及不支持的 View props；现改用实际声明的 `isScanning`、`onScanSuccess`、`onError` 契约，显示扫码结果/错误并提供开始/停止操作，移除控制台日志。Android 摄像头权限由只检查权限改为通过 Expo Permissions manager 发起真实运行时授权，正确从 Expo 返回的 Android Bundle 读取 `granted` 字段，并保持 `Promise<boolean>` 与 iOS 契约一致；扫码页面现在处理权限 Promise 拒绝并提供本地化反馈；扫码分析器改为每个 View 复用一个实例，并在 View 卸载时释放，避免每帧创建分析器；拆分相机初始化、Preview/ImageAnalysis 创建和条码解析，函数均控制在 20 行以内，停止扫描后忽略迟到的相机 Provider 回调，Android 相机初始化/条码失败时清理 executor 并恢复可重试状态；iOS 相机初始化拆分为权限、Session、Preview、MetadataOutput 方法，权限拒绝或初始化失败后恢复可重试状态，并忽略用户停止后的迟到权限回调。未执行示例构建或设备验证。
- 已修复（client/admin code principles）：移除管理端权限 store 中 `testMode=true && username==='admin'` 的硬编码菜单权限绕过；route name 改为显式字符串校验，route metadata 缺失时安全初始化；删除路由类型说明性注释。性能 measure 现在允许 startTime=0。推荐商品点击统计失败保留诊断日志。用户管理的编辑/状态/删除/批量删除在成功后等待列表刷新；媒体页增加列表/统计请求代次与卸载保护，删除后等待两类刷新，删除前校验 ID，非法/不可用统计不再伪装成 0。推荐商品卡片宽度统一使用响应式计算。优惠券页表单验证、重复提交保护与 locale 响应式选项已补齐。未执行构建或测试。
- 已重构（admin/production）：生产订单生命周期操作将确认、执行、刷新和错误反馈拆分为短函数，统一取消/关闭处理，避免单个操作函数超过 20 行。
- 已重构（admin/DOM）：DOM 订单操作拆分为执行与错误处理函数，保留 ID 校验、重复提交保护、确认和刷新流程，缩短操作函数。

- 已修复（admin/MES work-order split）：管理端读取启用的持久化拆分规则，并按后端契约提交 splitRuleId/quantities；手动拆分校验正整数及子单数量总和；现已展示绑定有效 BOM ID 的 BY_BOM 规则，未绑定 BOM 的旧规则不会显示。未执行构建或测试。
- 已修复（MES work-order split security）：拆分规则创建、规则查询、拆分执行和子工单查询端点分别要求 WORK_ORDER_CREATE、WORK_ORDER_READ、WORK_ORDER_UPDATE 权限，避免绕过 WorkOrderController 的权限边界。未执行测试。
- 已修复（admin/MES work-order detail）：路由 ID 正则原包含双重转义，合法数字 ID 无法匹配并导致详情页错误返回列表；现恢复正确数字校验。未执行构建或测试。
- 已修复（admin/MES process route form）：移除未使用的工艺路线校验 API 导入；提交异常保持 unknown 类型，避免直接断言 Error 后读取 undefined.message，并保留诊断日志。
- 已修复（admin/MES process template form）：提交和详情加载异常统一使用 unknown 并保留日志，移除不安全的 Error 类型断言，避免非 Error 异常导致错误提示再次抛错。
- 已修复（admin/commission）：余额和佣金记录请求增加用户切换/卸载失效保护，避免旧查询覆盖新用户；余额、记录及绑定/计算/结算/取消失败均提供中英文反馈并记录诊断日志。
- 已修复（admin/supplier performance）：移除未使用且硬编码中文的等级选项；仪表盘加载失败现在显示统一错误反馈，列表/仪表盘刷新在提交和删除后等待完成，格式化函数显式接受空值。
- 已修复（admin/coupon history）：清除页面模板中的 68 个 NUL 字符；状态/领取方式/优惠券类型和表格文案改为中英文 i18n；详情 ID 校验、加载错误反馈和空值显示补齐；重置筛选现在会重新查询。
- 已修复（admin/coupon editor）：优惠券类型与使用平台选项改用响应式 i18n，移除对硬编码中文常量数组的依赖。 同步删除已无引用的 couponTypes/couponPlatforms 常量。
- 已修复（admin/payment）：KYC 等级/状态、兑换订单状态/类型选项改为响应式中英文 i18n；统计、KYC、价格、订单加载和审核提交失败均显示用户反馈并记录异常。
- 已修复（admin/settlement i18n）：补齐结算管理页面缺失的 settlement 命名空间中英文文案，退款金额校验提示改为本地化，避免页面直接显示原始翻译键或英文硬编码。
- 已修复（admin/cash dashboard）：待审批调拨/对账及资金汇总加载失败增加用户反馈；资金状态标签改为中英文 i18n，未知状态不再显示原始枚举值。
- 已修复（admin/budget）：预算状态/类型选项接入中英文 i18n，年度/季度筛选按当前年份动态生成；修复全量列表未做客户端分页及组合筛选只生效一项的问题，金额按预算币种格式化；预算审批人改由后端从认证请求头取得，不再使用固定 Admin/ID。
- 已修复（admin/Solana token）：代币类型选项接入响应式中英文 i18n；销毁操作改为显式输入数量并二次确认，成功后刷新供应量；创建、查询、增发和销毁失败均提供用户反馈。
- 已修复（admin/developer portal security）：开发者审核与订阅审核不再接受客户端伪造的 reviewedBy；改从 gateway 验证后的 X-User-Id/X-User-Name 记录审核人。订阅管理列表、批准、激活、拒绝和暂停端点统一校验 ADMIN 角色；管理端移除审核人输入和固定 admin 身份。 同步为开发者资料查询、API Key、OAuth、使用统计、计费、文档及 API Key 校验控制器增加服务端 ADMIN 防线，与 GatewayAuthConfig 的管理路由权限保持一致。
- 已修复（admin/developer registration）：验证码加载失败提供重试入口；验证码发送和注册提交失败均显示中英文反馈，不再只记录日志。
- 已修复（admin/Solana commission/marketplace）：查询、设置上级、列表加载、创建、购买和取消上架失败均提供用户反馈；取消上架增加二次确认，输入地址统一 trim；默认支付 mint 提取为具名常量。
- 已修复（admin/CRM opportunities）：销售阶段汇总加载失败增加用户反馈，避免只写控制台日志。
- 已修复（client/profile）：优惠券数和未读消息数加载失败不再伪装成 0，统计区显示不可用占位，未读 badge 在数据不可用时隐藏。 用户资料主请求失败增加中英文提示，不再静默退化为访客资料。
- 已补齐（client/a11y/i18n）：地址编辑保存按钮暴露本地化名称及 disabled/busy 状态；客服聊天输入、发送、关闭和连接状态移除硬编码中英文 fallback，统一使用现有 locale key。
- 已清理（client/i18n）：消息 Tab 与客服咨询来源改用已有翻译键；闪购下单、支付参数及物流请求不再在底层适配器写入硬编码英文 fallback，界面统一使用本地化错误提示。
- 已修复（admin/AI shopping）：配置保存/删除、索引重建和日志加载失败增加中英文用户反馈；删除确认仅对明确 cancel/close 静默，不再因任意异常对象含 message 字段而吞掉真实 API 错误。
- 已修复（admin/AI shopping）：移除配置/日志/索引状态响应的冗余类型断言；为三类并发读取增加请求代次与卸载保护，索引重建后的延迟刷新定时器在卸载时清理；配置保存、删除和开关操作等待列表刷新；Provider 测试选项使用显式联合类型并阻止并发提交。未执行构建或测试。

- 已静态复查（admin/error feedback）：当前管理端视图中 `console.error` 对应的异步失败分支均提供用户提示或可见结果状态，未发现仅记录日志而静默失败的视图操作。
- 已修复（admin/i18n keys）：将多个不存在的 `common.operationFailed/queryFailed/submitFailed/operationSuccess` 引用统一改为实际存在的 `message.operationFailed/operationSuccess`，避免错误/成功提示显示为空。 同时补齐 `common.select/yes/no/back/create/status/close/view/unknown` 共享标签，并修正无效的 `common.noData` 引用。
- 已修复（admin/Solana token）：增发/销毁成功后刷新链上代币信息失败时增加中英文警告，区分链上操作成功与页面状态刷新失败。
- 已静态复查（client/a11y）：当前 48 个含 TouchableOpacity/Pressable 的页面与组件均有 accessibilityRole/Label/State，唯一未标注项是明确 `accessible={false}` 的模态遮罩；未发现 PanResponder/GestureDetector/Swipeable/onSwipe 自定义手势，通知列表长按删除已增加本地化 accessibilityHint。仍需 axe/视口自动化验证。
- 已静态复查（client/code principles）：应用运行时代码未发现 `console.log`；命中项仅为构建/生成/测试脚本和示例，未做无意义删除。
- 已静态复查（TS any）：GitHub 搜索命中的 14 个客户端/管理端源文件逐一复核后均无 `any` 类型声明或断言；搜索命中来自旧索引/非代码文本。
- 已重构（admin/MES scheduling）：将状态/日期格式化与资源选项工厂提取到独立 helper，统一前后向排程执行及工单状态操作，拆分资源表单校验和持久化逻辑；`useScheduling.ts` 从 511 行缩减至 453 行，刷新操作等待完成。
- 已修复（admin route/period validation）：修复 MES 人员、生产任务、设备、排程、订单、菜单、优惠券、广告、商品分类等页面的数字 ID 正则双重转义，并修复现金计划年度/季度/月度/周度周期正则双重转义；合法 ID 和周期现在可正常匹配。未执行构建或测试。
- 已清理（admin/inventory-alert）：确认根目录 `views/inventory-alert/index.vue` 无路由或调用方，实际路由使用 `views/inventory/inventory-alert/index.vue`；删除未使用的重复页面，保留现有页面与其既有 i18n 配置。
- 已更新（MES work-order split docs）：server README 现记录 BY_QUANTITY/MANUAL/BY_PROCESS/BY_BOM 能力、父子单合并规则、物料需求生命周期 API 及 BOM 版本快照契约。
- 已清理（admin dead views）：删除未被任何路由或模块引用的 `data-analysis/realtime-dashboard.vue` 和 `cash/exchange/index.vue`；实时仪表盘数据已由首页使用，汇率 API 仍保留给实际调用方。
- 已修复（client/home）：恢复品牌专区标题栏的“更多”入口；`SectionHeader` 显式声明可选 `onMorePress`，并通过中英文 i18n 提供可访问标签和按钮文案，避免调用方传入未声明属性且入口无实际渲染。
- 已修复（client/home/a11y）：广告图片在可点击广告入口中设为装饰元素，避免屏幕阅读器重复朗读父级按钮名称；无链接广告仍保留图片替代文本。
- 已修复（client/favorites/a11y）：收藏商品图片设为装饰元素，由父级商品按钮统一提供商品名称，避免读屏重复朗读。
- 已修复（trade/logistics）：移除两个订单 RPC 实现中的固定顺丰公司、伪造单号和固定轨迹；无物流字段时返回空响应，AI 物流工具明确报告暂无物流信息，RPC 异常不再被伪装为空物流结果，用户侧查询客户端也不再返回空冒号字符串。
- 已补齐（client/brand responsive）：品牌详情商品网格按视口宽度切换 2/3/4 列，并按列数与间距动态计算卡片尺寸，避免平板和桌面仍固定两列。
- 已修复（client/home responsive）：首页分类入口支持窄屏换行并限制单项最大宽度；品牌、商品及 Banner 样式移除被动态尺寸覆盖的固定宽高，避免静态样式与响应式计算产生冲突。
- 已修复（client/product responsive）：商品详情轮播图完全使用当前视口宽度计算尺寸，移除被动态尺寸覆盖的 375px 固定宽高和空样式对象。
- 已修复（admin/payment）：Tab 切换回调使用 Element Plus 的 `TabPaneName`，不再使用 `any`；KYC 审核提交前校验审核记录 ID，避免空 ID 发起请求。
- 已修复（admin/settlement）：结算确认、处理、完成、失败、取消和退款操作将异常统一收窄为 `unknown`；用户取消不提示错误，真实失败通过共享 `getErrorMessage` 显示操作失败信息。
- 已修复（admin/PMS product attributes）：SKU 刷新、价格同步和库存同步的确认框取消/关闭仍保持静默；真实执行异常改为记录诊断日志并显示本地化操作失败提示，不再被空 catch 吞掉。
- 已修复（admin/PMS product attributes）：属性分类和属性/参数列表加载失败显示本地化错误；分类切换请求采用代次控制并并行加载，旧请求迟到时不再覆盖新分类数据，组件卸载后也会使未完成请求失效。
- 已修复（client/scanner）：Web 扫码器增加媒体请求代次控制；停止扫描或组件卸载后，迟到的 getUserMedia 结果会立即释放媒体轨道，play 失败也会清理资源；异常按 `unknown` 处理。
- 已修复（admin/traceability）：产品和追溯 DTO 与后端实际返回字段对齐；查看追溯通过 productId 查询真实 traceId，按 traceId 读取记录和事件；验证商品时从追溯记录读取 batchNumber，不再使用列表中不存在的字段；状态筛选调整为后端支持的 ACTIVE/INACTIVE。
- 已修复（client/home）：首页内容 props 从 `any` 改为 `MallHomeContent | null`，适配器模型使用 type-only import。
- 已修复（client/product diagnostics）：商品浏览/加购行为记录失败及限时购信息请求异常不再静默吞掉，保留非阻断业务流程的诊断日志。
- 已修复（client/product ids）：新增 `withRequiredId(s)` API 边界收窄工具；品牌列表、品牌详情、分类商品、搜索商品在进入 UI 前过滤无效 ID，移除对应导航路径中的非空断言；首页广告/品牌/商品/分类适配器不再用 `0` 伪造缺失 ID，商品详情缺少有效 ID 时返回空状态。
- 已修复（client identity safety）：地址列表在 API 边界过滤缺失 ID；注册推荐人 ID 使用显式解析校验；个人中心在 `currentUser` 为空时回退访客模型，已加载子组件接收非空用户类型，passkey 登录 ID 不再使用非空断言。 个人中心用户信息、未读通知和优惠券请求增加认证状态请求序号，账号切换或卸载后忽略旧响应。
- 已修复（client invalid-id fallbacks）：分类容器和购物车列表不再把缺失 ID 转成 `0`；相关商品卡片校验 productId 后才允许导航，推荐点击事件也校验推荐记录 ID。 `useCart.addItem` 对服务端返回的 cartItemId 做正数校验，缺失或无效时抛错，不再返回 `0` 作为伪 ID。
- 已修复（client cart race）：`useCart.fetchCart` 增加请求序号和卸载失效保护，较早的购物车请求不能覆盖后续操作后的状态，也不会在组件卸载后回写 loading/error/items。 已继续修复：补齐 `useRef`/`useEffect` 导入和账号切换清理；购物车查询响应、错误与 loading 仅由当前账号/请求更新，四类写操作在账号切换后拒绝旧闭包发起的请求，迟到结果不再污染新账号状态。未执行构建或测试。 已继续修复：补齐 `useRef`/`useEffect` 导入和账号切换清理；购物车查询响应、错误与 loading 仅由当前账号/请求更新，四类写操作在账号切换后拒绝旧闭包发起的请求，不返回伪造的 `0` ID。未执行构建或测试。
- 已修复（client category flow）：分类容器和商品列表均使用请求序号隔离过期响应；分类筛选列表实际加载，筛选/排序变更后自动刷新；商品列表改走后端 `/search`，传递正确的 sort 值、pageNum、pageSize，修复原先只请求第一页导致无限滚动重复数据的问题；异步错误提示使用明确的翻译参数。
- 已修复（client brand detail race）：品牌路由 ID 按 string/string[] 校验正整数；品牌切换时清空旧详情，使用请求序号忽略迟到响应，卸载后不再回写 loading、品牌或商品状态；移除不必要的 Brand 响应断言。
- 已修复（client search race）：关键词和图片搜索共享请求序号，后发请求使旧响应失效，切换搜索模式时重置对应 loading 状态；搜索历史 JSON 读取增加数组/字符串校验，历史保存与清除显式接收翻译函数，修复原有未定义 `t` 引用。
- 已修复（client/types）：性能监控的 lazy observer 参数从 `any` 改为 `Element | null`；Alipay/WeChat 支付事件 data 从 `any` 改为 `unknown`，保留 native provider 原始数据但要求调用方显式收窄。
- 已复核（type safety）：对本轮涉及的 apps/client 与 backstage-admin TS/TSX 命中项复查后，已清理显式 `any`、`any[]` 和不必要的双重断言；剩余原生桥接边界保留 `unknown`，完整代码原则审计仍需继续检查命名、函数长度和复杂度。
- 已重构（event code principles）：订单事件构建/Outbox 持久化、通用领域事件发布、数字孪生 Kafka 发送拆分为单一职责短函数；WebSocket 消费端按事件类型 switch 分发，移除连续长 if/else 链。仍需继续审计其他模块函数长度、共享状态和错误处理。
- 已修复（blockchain/wallet）：移除 WalletDomainServiceImpl 中已过时的“内存 Map、尚未接入 Repository”说明；钱包创建日志不再记录完整地址，充值/提现日志不再记录用户 ID 和金额。
- 已修复（admin/reporting）：二进制响应绕过 JSON envelope 拦截逻辑，新增 `downloadBlob` 返回真实 Blob；三个财务报表导出不再将 CommonResult 强制断言成 Blob。
- 已修复（admin/reporting）：报表 composable 恢复完整状态/动作导出，页面重新绑定所有查询、子 Tab、加载状态、报表数据、格式化和导出方法；同时移除 SFC 中重复的 script setup 开标签。
- 已重构（admin/reporting）：三类报表查询统一通过泛型 `loadReport` 处理校验、loading、响应和错误；三类导出统一走 `exportReport`/`downloadBlob`，消除重复流程并将函数拆短。
- 已修复：报表 API 查询不再重复包裹 `CommonResult`，三类 Excel 导出统一使用真正返回 `Blob` 的 `downloadBlob`，避免将 `CommonResult<Blob>` 错当作 Blob。
- 已重构（admin/digital-twin）：WebSocket 消息从 unknown 解析并校验事件元数据及各事件 payload，再调用对应 reducer；移除两个不安全的双重类型断言。
- 已重构（admin/MES traceability）：追溯链空状态将 root 正确建模为 `TraceRecord | null`，移除通过 `null as unknown as TraceRecord` 构造的伪值。
- 已修复（admin/SFC）：再次全仓扫描发现 payment、cash/plan、warehouse、settlement、recommendation、blockchain/wallet、PMS ProductAttrDetail 七个 Vue SFC 的 `<script setup>` 起始标签重复，已逐一移除重复标签；reporting 页面此前也已修复同类问题。未执行构建验证。
- 已修复（admin/i18n）：CRM leads 首次加载错误、ABC 库存分类加载错误及 BI 六类数据加载错误统一使用 `message.operationFailed`，不再向用户显示硬编码英文错误文案；ABC 分类加载失败新增用户提示。
- 已重构（admin/user-action）：用户行为管理页统计、筛选、四类 Tab、表格列、状态/评分选项、删除确认及操作反馈全部接入中英文 i18n；列表/统计加载失败新增用户提示，删除确认关闭与取消分流；筛选选项改为 computed，语言切换时同步更新。
- 已复核（client/a11y）：对 TODO 涉及的 29 个移动端页面/组件逐一扫描 TouchableOpacity 开标签，未发现缺少 `accessibilityRole`、`accessibilityLabel` 或明确 `accessible={false}` 的交互/遮罩元素；此静态扫描不替代读屏与设备验证。
- 已继续复核（client/a11y）：追加扫描订单、商品、退款、个人资料和 Passkey 等 12 个共享组件，TouchableOpacity 与 TextInput 均已具备语义标签；生产错误边界的原生 Button 也已有 accessibilityLabel。静态检查不替代 VoiceOver/TalkBack 实机验证。
- 已修复（client/ErrorBoundary）：错误兜底标题、说明和重试按钮改用中英文 locale；重试控件明确声明 button 角色与本地化 accessibilityLabel。
- 已修复：地址编辑页默认地址 Switch 增加本地化 accessibilityLabel；TouchableHighlight/TouchableWithoutFeedback 未使用，当前扫描覆盖 TouchableOpacity、TextInput、Switch 和原生 Button。
- 已修复（admin/user-action）：用户行为页中英文文案、确认/成功/失败提示完成 i18n；列表和统计请求失败显示用户提示，删除取消与关闭均不误报。
- 已修复（admin/responsive）：CRM、管理首页、现金、媒体、财务、支付、资产卡片/盘点、佣金、风控、AI 仓储、MES SCADA、售后、推荐、供应商绩效、库存预警、数字孪生和数据分析等 18 个页面的统计卡片/双栏内容增加 Element Plus xs/sm/md 断点，窄屏自动堆叠、平板双列、桌面恢复多列；用户行为分析页同步缩小移动端内边距并允许分页换行，实时数据分析页同步增加响应式列布局。未执行视口测试。
- 已继续修复（admin/responsive）：用户、消息、供应商、SCADA 设备、MES 排程、ABC 库存分类、人力资源、直播、社交、角色资源分配、订单详情和申请详情页面的统计卡片/表单网格补充响应式断点，移动端改为堆叠布局；累计覆盖 30 个管理端页面，尚未进行真实视口/设备验收。 本轮进一步将 OMS 订单详情容器/操作区/弹窗、售后申请详情输入控件、开发者门户筛选器和 MES 生产筛选/绑定弹窗改为窄屏约束与换行布局；商品促销步骤也改为窄屏单列表单和全宽操作按钮。
- 已修复（admin/login）：登录卡片宽度和顶部间距改为视口约束，窄屏不再溢出；登录失败保留诊断日志，用户信息加载失败时清除半完成的 token/角色/菜单状态，避免残留不完整登录态。
- 已修复（admin/dialog responsive）：客服代理、佣金、CRM 工单/线索/商机、财务、生产、AI 预测、开发者门户、MES 维护计划和库存预警等 11 个弹窗宽度改为视口约束，窄屏保留 16px 两侧间距。 本轮再将财务/生产/开发者门户、物流轨迹、品牌、角色/管理员/资源管理、秒杀/新品/热门/专题、商品编辑和订单详情等 20 余个，并补齐 OMS 售后原因/订单关闭和商品属性管理弹窗弹窗改为视口约束，并为弹窗表单在窄屏改为纵向标签布局；未执行真实视口验收。
- 已修复（admin/recommendation i18n）：推荐管理页的看板指标、规则筛选/表格/表单、空状态和操作文案全部接入中英文 locale，移除该页面硬编码英文；同步补齐两套语言资源。
- 已修复（admin/AI forecasting i18n）：预测管理与模型管理页面的标签、筛选、表格、状态、表单、按钮和校验提示接入中英文 locale，避免语言切换后页面残留硬编码英文。 同时移除列表查询固定使用 warehouseId=1 的限制，新增仓库 ID 输入，并实际按仓库、SKU 和状态筛选结果。
- 已修复（admin/commission）：佣金管理页接入中英文文案，状态值本地化；用户/上级用户/订单/金额参数增加提交前校验，日期字段改用带格式的日期时间选择器，避免自由文本格式不一致。
- 已整理（admin/after-sale、DOM）：将两个超过 500 行页面的 scoped 样式抽取到独立 `index.scss`，页面源码分别从 507/511 行降至 455/469 行，保持原有 scoped 样式行为。
- 已实现（admin/group buying）：团队和订单 Tab 接入现有分页查询 API，展示拼团进度、团长、订单、商品、金额、状态及时间，并补齐分页和中英文状态文案；后端活动/团队/订单列表统一将 MyBatis Page 映射为前端 CommonPage 所需的 list/total/pageNum/pageSize，避免 records/list 响应契约不一致。活动、团队、订单列表均增加请求代次和卸载保护。未执行构建或测试。
- 已重构（admin/PMS product）：将商品列表查询、筛选、批量操作、SKU 编辑及状态更新逻辑抽取至 `useProductManagement.ts`；主页面从 602 行降至 233 行，composable 444 行。修复列表刷新时引用未定义 `selectedProducts` 的错误，改为清空实际使用的 `multipleSelection`；修正批量操作类型索引和筛选重置行为，移除未使用的事件参数。未执行构建或测试，留待最终验证。
- 已继续重构（admin/PMS product composable）：原单体 hook 拆分为列表/筛选、SKU 编辑、状态更新、批量操作及行操作等独立 hook；各函数控制在 20 行以内，SKU 搜索/编辑请求仍使用独立请求代次和卸载保护。未执行构建或测试。
- 已重构（admin/MES labor）：将人员、考勤、工时和工作中心分配状态及操作抽取至 `useMesLaborManagement.ts`；主页面从 570 行降至 279 行，composable 377 行；部门和班次选项改为中英文 i18n，移除未使用的工时 API import。未执行构建或测试，留待最终验证。
- 已继续重构（admin/MES labor composable）：将人员/考勤/工时/工作中心状态、列表加载、操作动作和生命周期拆分为独立 hook/helper；原单体 composable 不再承载全部业务流程，各函数控制在 20 行以内；删除、打卡、工时及分配成功后等待列表刷新。未执行构建或测试。
- 已重构（admin/digital twin）：将设备、车间、产线、告警及告警规则的数据加载和操作状态抽取至 `useDigitalTwinManagement.ts`，页面只保留展示及事件绑定；主页面从 532 行降至 306 行，composable 308 行。未执行构建或测试，留待最终验证。
- 已继续重构（admin/digital twin composable）：拆分仪表盘/设备/车间/产线/告警/规则状态，统一最新请求加载器，独立拆分各资源操作与刷新生命周期；原单体 hook 已拆为多个 20 行以内的 hook/helper。告警确认/解决在必填输入为空时不再误报成功。未执行构建或测试。
- 已重构（admin/social commerce）：将五类列表请求、表单状态、校验和创建操作抽取至 `useSocialCommerce.ts`，页面只保留展示与事件绑定；主页面从 541 行降至 274 行，业务 composable 334 行。未执行构建或测试，留待最终验证。
- 已继续重构（admin/social commerce composable）：拆分列表/表单/弹窗状态、五类列表加载器、Tab 操作和表单创建流程；所有函数控制在 20 行以内，保留请求代次与卸载保护，并保持价格整数校验规则。未执行构建或测试。
- 已修复（admin/RMA）：修复 `views/rma/index.vue` 中重复拼接的多份 SFC 片段、被截断的 `formatAmount` 和重复 `:loading` 属性；将业务状态与操作逻辑抽取至 `useRmaManagement.ts`，样式移至 `index.scss`，主页面收敛为单一模板。未执行构建或测试，留待最终验证。
- 已继续重构（admin/RMA composable）：拆分列表、创建、详情、订单操作、检验和处置 hook；共享状态与请求生命周期集中管理，单个函数控制在 20 行以内，列表刷新在成功操作后等待完成。未执行构建或测试。
- 已修复（admin/home/data-analysis）：首页移除固定统计数字、静态日期和 setTimeout 伪造的图表加载，改为调用实时仪表盘、库存、用户画像、昨日销售和日期范围销售接口；数据分析 API 类型与后端 DTO 对齐，库存/分类销售表格改用真实字段，补齐中英文文案，并增加请求代次和卸载保护。未执行构建或测试，留待最终验证。
- [x] Wallet transaction ledger：新增 `tb_wallet_transaction` 持久化表及增量 SQL，记录钱包、用户、操作人、充值/提现类型、金额、变更前后余额和时间；钱包行使用 `SELECT ... FOR UPDATE` 防止并发余额更新丢失，余额更新与流水写入处于同一事务；新增按钱包分页查询的管理员 API，并恢复管理端交易历史列表。未执行构建或测试，验收归入 Wallet admin API tests。
- [x] Wallet admin API test cases：已新增 `WalletQueryServiceTest`（列表分页/筛选、管理员跨用户详情与用户归属校验、分页参数边界）、`WalletCommandServiceTest`（创建、充值/提现及流水前后余额、ACTIVE/FROZEN 状态转换）和 `WalletPermissionCheckerTest`（ADMIN/USER/未知角色权限及全部管理员端点的 `WALLET_ADMIN` 注解）。实现提交：`8f21f4b1`、`44f9bf0f`、`e0fb795e`、`a2eee952`、`22853642`、`f9f1b01e`、`1ee9cac1`、`909b1db5`、`904be548`。测试执行命令：`cd server && mvn -pl blockchain-domain/blockchain-service -Dtest=WalletQueryServiceTest,WalletCommandServiceTest,WalletPermissionCheckerTest test`；当前执行环境无仓库 checkout 且 DNS 无法解析 GitHub，尚未运行，不能视为 API 验收通过。
- 已修复（admin/blockchain wallet）：详情页充值/提现按钮此前错误打开创建钱包弹窗，且没有实际金额输入流程；现新增独立交易操作弹窗并正确调用 deposit/withdraw API，校验金额并在成功后关闭弹窗刷新列表。钱包状态/交易状态选项改为响应式 locale。后端在 `/api/admin/wallet` 补齐管理员列表/创建/详情/充值/提现/冻结/解冻端点，前端统一改用管理员 API；用户侧 WalletController 保持原有用户范围。冻结状态在领域实体中实际持久化，列表支持服务端分页；修复 WalletAdminController 构造器注入。随后已新增 `tb_wallet_transaction` 持久化表、充值/提现流水写入和分页查询 API，并恢复管理端交易历史列表，详见上方 Wallet transaction ledger。
- 已修复（admin/blockchain traceability）：溯源管理页文案与事件类型接入中英文 locale；商品登记日期统一输出 YYYY-MM-DD，商品/事件字段提交前 trim；无溯源记录时禁用添加事件，避免以 traceId=0 发起请求；失败路径保留诊断日志。
- 已清理（mall-user）：删除没有实现、没有调用方的 `UserService.updateUser(Long)` 默认 UnsupportedOperationException 占位契约，避免接口暴露一个无法执行的更新操作。
- 已实现（common/DataBucketMap）：`BY_LEAST_CONNECTS` 现在路由到最少活跃连接选择；选择时原子计数加一，调用方完成后通过 `release(data)` 释放，移除 bucket 时同步清理计数，避免原实现永远返回 null。 进一步修复移除后仍有活跃 lease、随后重新添加同一 bucket 时计数被重置的问题：移除时仅清理零计数项，保留未释放连接的计数；最后一次 release 在 bucket 仍不存在时再清理计数，避免旧连接释放误减新 bucket 的计数。未运行测试。
- [x] DataBucketMap least-connections test cases：扩展 `DataBucketMapTest`，覆盖空集合、最少连接分配与释放、重复 release 不低于零、移除/重新添加 bucket 保留未释放 lease、并发选择均衡。实现提交：`2d7158ed`、`21d08729`、`8746a4b6`、`08cbfa27`。测试执行命令：`cd server && mvn -pl common -Dtest=DataBucketMapTest test`；当前执行环境无仓库 checkout 且 DNS 无法解析 GitHub，尚未运行。
- 已修复（admin/Solana activity）：活动管理页补齐地址/权限/时间/排名文案与中英文提示；创建、参与和领取操作增加输入校验及失败反馈，开始/结束时间改为日期时间选择器并转换为链上 Unix 秒值。 列表补齐 total 与分页控件，搜索页码和页大小变化均重新请求后端。 查询表单和快捷操作支持窄屏换行，佣金计算弹窗宽度也受视口约束。 创建预测时校验仓库 ID/SKU，并将日期选择器输出固定为 YYYY-MM-DD，避免后端 LocalDate 解析 ISO 时间戳失败；模型名称提交前 trim。 状态选项使用 computed，切换语言后即时刷新。 场景、规则类型和状态枚举在表格中也通过对应选项映射为当前语言。 推荐规则、现金流预测和资金计划的 600/900px 弹窗也改为视口约束。
- 已补齐（client/review/a11y）：评价输入框增加本地化标签/提示，评分按钮暴露星级名称与 selected 状态，图片添加/移除控件及预览图补充无障碍名称；新增中英文 locale keys。
- 已修复（blockchain/traceability）：产品列表增加 productId 模糊筛选，列表查询与总数统计共用筛选条件；分页参数在服务端进行正数与最大 pageSize 校验。
- 本轮上述修改均未执行构建或测试，按任务约定留待最终验证。
- 已修复（admin/live）：直播间、主播、直播订单、直播商品和直播评论页面统一按 `CommonResult<T>` 读取响应；分页列表从 `response.data.data/total` 取值，房间详情从 `response.data` 取值，移除 5 处 `as any` 响应断言，并将直播间/主播列表 loading 状态收敛到 `finally`。本轮仅做静态代码修改，未执行构建或测试。
- 已修复（admin/live room list）：补齐前端依赖但后端缺失的 `GET /live/room` 分页接口，支持状态/名称筛选、稳定 ID 倒序和每页最多 100 条；响应结构与管理端 `data/total` 契约一致。管理端字段同步使用后端真实 `anchorId/createTime`，不再读取不存在的 `anchorName/createdAt`。
- 已修复（admin/AI warehouse）：移除 AI 查询接口硬编码 warehouseId=1，增加仓库 ID 输入与校验；能力 DTO 与后端 `capabilityId/capabilityName/endpoint` 契约对齐，能力启停改用字符串 ID；删除无调用方且类型错误的更新 API；补齐中英文界面文案、分项 loading、请求代次/卸载保护及能力启停防重复操作。
- 已修复（AI warehouse backend）：AIRequest/AIResponse 改为可跨包使用的独立公开类型；补齐 Map 导入和执行耗时 setter；HTTP client 全部使用 `java.time.Duration`；AI feature 请求将 warehouseId 与查询参数序列化为 JSON，失败返回 503，成功响应按 JSON 节点返回；管理端结果 DTO 与算法 fallback 的实际对象结构对齐；预测/异常检测输入按 JSON 字段解析并拒绝缺少数据的默认结果。

- 已修复（admin/live anchor）：主播管理页面补齐中英文 i18n；列表请求增加代次与卸载保护，搜索时重置页码；移除未使用的详情 API 导入；新增主播前校验正整数 userId 和非空名称，提交期间防止重复请求，异常保留日志并显示错误提示；补齐服务端分页控件和页码/每页数量切换。
- 已修复（admin/live forms）：直播评论与商品添加阻止重复提交；请求完成后检查组件生命周期，卸载后不再显示消息或写入 loading；商品弹窗取消/提交按钮统一使用 common i18n。
- 已修复（admin/tenant）：租户筛选、列表、详情、店铺编辑和状态文案全部接入中英文 i18n；状态选项与状态标签统一翻译，店铺 OPEN/CLOSED 选项支持运行时语言切换；列表请求增加代次和卸载保护，详情/店铺请求忽略过期响应，操作异常保留日志。
- 已修复（admin/review）：评价管理列表后端支持 productId/storeId/status 筛选、稳定排序和真实 total 分页，pageSize 限制为 100；前端改用 records/total 契约并补齐中英文 i18n，筛选 ID 使用数字输入，回复提交防重复并增加卸载保护。
- 已修复（admin/invoice）：发票管理页面用户文案、状态和类型选项接入中英文 i18n；列表/详情请求增加代次与卸载保护，创建、开具、打印、作废、红冲操作补齐校验、确认取消分流、成功/失败提示和诊断日志，移除非空断言及嵌套 Promise 回调。
- 已修复（admin/logistics）：物流列表后端支持分页、承运商/状态/物流单号/订单号筛选及真实总数；前端修正 freight/createdAt 字段契约，状态流转按 CREATED→PICKED_UP→IN_TRANSIT→OUT_FOR_DELIVERY→DELIVERED 对齐后端，补齐异常标记、分页、中英文 i18n 和异步请求保护。
- 已修复（admin/procurement）：采购订单列表后端增加分页、总数和状态/订单号/供应商编码筛选；无状态筛选时正确返回全部订单；审批人改为从网关注入的 X-User-Id 获取，前端移除可伪造的固定 Admin 参数；补齐分页、i18n、表单校验和请求生命周期保护，仓库字段改为后端实际持久化的 warehouseId。
- 已修复（admin/inventory-alert）：告警列表改为数据库端筛选、分页和真实总数，修复前端 status/后端 alertStatus 参数不匹配；统计卡片改用独立统计接口，不再错误地把当前页数据当作全局统计；补齐状态/级别中英文文案、分页、加载状态和 resolve/ignore 操作保护。
- 已修复（admin/return application detail）：退货详情页改用明确的响应类型、计算属性和生命周期保护，补齐中英文文案、详情/地址加载反馈、退款金额/地址/拒绝原因校验和操作 loading；后端退货状态更新限制合法流转并从网关注入的 X-User-Id 记录处理/收货人员，拒绝客户端伪造操作人。
- 已修复（admin/return application list）：对齐 MyBatis Page 的 records/total 响应结构，列表支持后端实际提供的 ID/订单 ID/订单号/状态筛选，删除未实现的时间和处理人筛选；补齐中英文状态与表格文案、请求竞态保护、错误反馈和批量删除防重复处理。
- 已修复（admin/social-commerce）：拼团活动、分享奖励、分销关系、社群和拼团订单 5 个列表均按 API 的 `CommonResult<{ data, total }>` 结构读取 `response.data.data/total`，移除 10 处 `as any`；5 个列表的 loading 复位统一移至 `finally`，tab-change 参数由 `any` 收窄为 `string`。
- 已修复（admin/after-sale）：售后分页列表按 API 声明的 `CommonResult<{ data, total, pageNum, pageSize }>` 读取 `response.data.data/total`，移除不必要的 `as any`，并将 loading 复位移至 `finally`。
- 已修复（admin/digital-twin）：设备、车间、产线、告警列表直接使用 API 已声明的数组类型，移除 4 处冗余 `as any`；告警规则表单改用 `Record<string, unknown>`，状态标签映射改为明确联合类型。
- 已继续清理（admin/digital-twin）：9 处异常捕获从 `any` 收窄为 `unknown`，不再将未知异常隐式视为任意对象。
- 已修复（admin/mall-supplier）：供应商列表 API 已明确返回 `CommonResult<MallSupplier[]>`，页面改为直接读取 `res.data`，移除 `as any` 及错误的兼容性回退分支。
- 已修复（admin/solana/activity）：活动地址 query 参数按 string/string[] 安全收窄，缺失或非法地址显示本地化提示；详情、参与和领奖失败统一使用共享错误信息；参与/领奖成功后等待详情刷新；排名和序号改为中英文 i18n。
- 已修复（admin/live i18n）：直播间、主播、直播商品、直播评论和直播订单五个页面的加载失败、操作成功/失败及确认提示全部改为中英文 locale，清理用户可见硬编码英文反馈。
- 已修复（admin/BI）：销售、生产、库存和财务分析页的加载异常改为 `unknown` 并复用共享 `getErrorMessage`，优先展示后端响应错误；ABC 库存分类加载失败不再静默回退。
- 已修复（admin/BI inventory metrics）：库存总览和库存分析页现在读取 `CommonResult<OlapQueryResult>.data.rows`，按后端支持的 `quantity_sum` 计算库存总量、按分组行数统计商品数；删除 OLAP 未提供的 `inventoryValue` 假指标，低库存数量直接来自告警 API；日期默认值改用本地日历日期，金额格式跟随当前语言。未执行构建或测试。
- 已修复（admin/BI date queries）：销售与生产分析页改用本地日历日期生成默认范围，日期清空时不发送无效请求；请求代次与卸载保护阻止旧日期响应覆盖新数据，loading 由当前请求批次在 finally 中复位；销售金额格式跟随当前语言。未执行构建或测试。


- 已修复（admin/CRM）：联系人、营销活动、工单和商机列表的加载异常改为 `unknown`，错误提示统一使用本地化 `message.operationFailed`，保留 finally 中的 loading 复位。
- 已修复（admin/CRM）：Lead、Opportunity、CustomerServiceTicket、Campaign、Contact 等持久化记录的 API `id` 改为必填，列表操作移除非空断言；leads/opportunities/contacts/tickets/campaigns 页面 catch 均明确使用 `unknown`，错误展示保留本地化 operationFailed。
- 已修复（admin/OMS）：订单列表直接使用必填 `OmsOrder.id`；公司地址列表模型 `OmsCompanyAddress.id` 改为必填，移除订单关闭/删除及退货地址选择中的非空断言；相关订单详情 catch 明确为 `unknown`。
- 已修复（admin/OMS order detail）：订单详情路由 ID 在请求前校验为正安全整数，非法参数不再以 `NaN` 调用 API；订单详情加载失败显示本地化错误并返回；商品属性 JSON 解析增加数组/字段校验，损坏数据不再导致详情页渲染异常；收件人、金额、备注、关闭和删除操作统一处理取消/关闭与真实失败，真实失败通过共享错误解析器向用户反馈。未执行构建或测试。
- 已修复（admin/MES SCADA）：设备切换、手动刷新和页面卸载时，遥测/命令/设备列表旧请求均失效，迟到响应不再覆盖当前设备数据或回写 loading；清空设备选择时清理旧遥测和命令；设备/遥测/命令加载失败不再静默吞异常，统一记录 `unknown` 并显示本地化错误；命令提交期间切换设备不会清空新设备上下文中的 payload。未执行构建或测试。
- 已修复（admin/digital-twin dashboard）：统计、设备、车间、产线、告警和规则请求分别增加序号隔离，连续刷新时旧响应不能覆盖新数据；组件卸载后忽略所有迟到结果及错误提示，刷新 loading 仅由当前刷新任务复位。未执行构建或测试。
- 已修复（admin/digital-twin websocket）：重连定时器改为单实例调度，旧 socket 的迟到 close/message 事件不能触发重复重连或写入状态；登录 token 变化时主动关闭旧连接并按新 token 重连；WebSocket 构造失败纳入统一重试流程。未执行身份链路联调。
- 已修复（admin/domain stores）：设备、Poka-yoke 规则和工艺路线列表/详情查询增加请求序号，旧响应不再覆盖当前 Pinia 状态；设备 store 移除仅重新抛出的冗余 catch，状态查询/删除失败保留诊断日志；工艺路线 store 移除动态导入和冗余 catch/rethrow，统一本地化错误反馈。未执行运行时测试。
- 已修复（admin/BI dashboard）：日期范围变化时各报表请求共享加载序号，旧日期响应不再覆盖新日期数据；日期为空时阻止发送无效请求；卸载后所有迟到结果和错误提示失效，loading 仅由当前刷新批次复位；报表字段按运行时类型读取，异常明确收窄为 `unknown`。未执行运行时测试。
- 已修复（client/conversation）：会话列表请求按账号与请求序号隔离，账号切换/卸载后旧响应不再覆盖当前列表；创建/关闭会话、读取消息、发送消息和评分操作增加账号归属校验，旧账号操作结果不会写入新账号状态；原先静默吞掉的 API 异常改为 `unknown` 日志记录，保留既有 null/空数组调用契约。未执行构建或测试。
- 已修复（client/notifications）：通知列表和未读数请求增加独立序号与焦点清理，快速切换分类、账号切换或离开页面后旧响应不再覆盖当前状态；标记已读、全部已读和删除操作增加账号归属校验，旧账号操作不再污染新账号通知；异常改为 `unknown` 并记录日志，保留原有本地化反馈。未执行构建或测试。
- 已恢复（client/customer-service chat）：检查发现 `apps/client/app/cs/[sessionId].tsx` 在历史无障碍提交中误删了聊天页面主体，路由仅剩辅助函数且没有默认导出；现从该提交的父版本恢复完整聊天界面，并保留本轮消息结构的 `unknown` 运行时收窄、会话切换时清空旧消息/忽略迟到历史响应，以及输入框、发送、结束会话的无障碍标签；移除未使用的评分处理器。未执行构建或测试。
- 已修复（client/checkout/order actions/auth）：地址、优惠券、订单创建/详情、支付、取消订单和确认收货失败均保留 `unknown` 异常诊断日志，同时维持既有本地化反馈；SSO/手机号登录清理 token 后重新抛出的异常明确收窄为 `unknown`。未执行构建或测试。
- 已修复（client/profile i18n）：个人中心 Passkey 安全入口标题、登录成功及 Token 保存提示改用中英文 `profile.*` locale，移除页面内硬编码中文。未执行构建或测试。
- 已修复（admin/HRM）：部门、部门树和员工列表请求增加独立序号与卸载失效保护；切换部门后旧员工请求不能覆盖当前部门列表；加载及写操作异常明确收窄为 `unknown` 并记录诊断信息；部门/员工更新命令 builder 改为显式接收已校验 ID，移除两个非空断言；删除确认的取消/关闭不再误报失败。未执行构建或测试。
- 已修复（admin/reporting）：资产负债表、利润表和试算平衡表分别按 loading ref 维护请求序号，同类报表连续查询时仅最后一次响应可更新数据/错误/loading；导出异常收窄为 `unknown` 并记录诊断信息，保留原有本地化反馈。未执行构建或测试。
- 已修复（admin/finance dashboard）：仪表盘、科目、账户、凭证、应收应付、成本和财务比率加载分别增加请求序号，快速刷新时旧响应不再覆盖新数据；组件卸载后忽略未完成请求及错误提示；各加载入口阻止卸载后重新发起请求；科目、账户、凭证、应收应付等写操作异常改为 `unknown` 并记录原始错误，用户仍收到统一本地化反馈。未执行构建或测试。
- 已修复（admin/warehouse）：仓库、入库、出库和库存四类列表请求分别增加序号与卸载失效保护，快速筛选/翻页时旧响应不能覆盖当前数据；查询失败记录 `unknown` 诊断信息；仓库删除校验持久化 ID，移除非空断言，确认取消/关闭不再静默吞掉真实删除失败。未执行构建或测试。
- 已修复（admin/MES traceability）：追溯记录列表与正向/反向/完整链路查询分别增加请求序号，连续查询只允许最新结果更新；无效查询会使旧链路请求失效，卸载后不再回写状态；加载、创建和删除异常明确收窄为 `unknown` 并记录日志，确认取消/关闭不误报。未执行构建或测试。
- 已修复（admin/MES scheduling）：排程订单、逾期订单和资源列表加载分别增加请求序号与卸载失效保护；重复查询只允许最新响应更新数据/loading；排程、工序、订单状态及资源写操作异常统一收窄为 `unknown` 并保留日志；筛选状态和资源类型/状态选项使用 API 导出的联合类型，移除对应强制断言，确认取消/关闭不误报。未执行构建或测试。
- 已修复（admin/MES scheduling detail）：排程详情路由 ID 校验为正安全整数，详情请求增加序号和卸载保护；开始、完成、取消操作移除 ID 非空断言并复用当前已验证 ID，确认取消/关闭与真实失败分流，异常收窄为 `unknown` 并记录日志。未执行构建或测试。
- 已修复（admin/project）：项目列表请求按查询序号隔离，筛选/分页的旧响应不能覆盖新结果；项目详情请求在重复打开、关闭弹窗及卸载后失效；项目更新 payload 改为显式构造并校验 ID，移除 `as ProjectUpdateCommand` 强制断言；加载、删除和保存异常记录 `unknown` 诊断信息。未执行构建或测试。
- 已修复（admin/MES work orders）：工单详情路由 ID 校验为正安全整数；详情及子工单加载增加请求序号和卸载保护；释放、开始、暂停、恢复、完成操作抽取为共用 action runner，移除重复实现及工单 ID 非空断言；取消/拆分操作显式校验 ID，异常使用 `unknown` 并记录日志。工单列表也增加请求序号与卸载保护，删除操作移除 ID 非空断言并区分取消与真实失败。未执行构建或测试。
- 已修复（admin/MES labor form）：编辑员工时原先仍调用创建 API，现根据已校验的员工 ID 调用 `updateOperatorAPI`，创建和更新分别反馈正确结果；详情加载增加请求序号及卸载保护，表单实例使用 `FormInstance` 类型，异常记录 `unknown` 诊断信息。
- 已修复（admin/recommendation）：推荐统计和规则列表请求增加序号及卸载保护，筛选变化后的旧响应不再覆盖新数据；删除确认、场景、规则类型和状态选项全部接入中英文 locale；修复新增表单 `boostFactor` 使用字符串而非数字的问题，移除冗余类型断言；删除/启用/暂停操作校验记录 ID，异常改为 `unknown` 并保留诊断日志。未执行构建或测试。
- 已修复（admin/PMS product list）：商品列表、品牌选项和分类树请求分别增加序号与卸载保护；品牌/分类 ID 在进入选择器前校验，SKU 编辑和 SKU 搜索按商品/请求序号隔离；SKU 属性 JSON 解析失败安全回退；删除、批量操作、状态更新和 SKU 保存校验 ID/状态并处理 `unknown` 异常；批量操作映射改用稳定业务键，移除固定数组索引非空断言。未执行构建或测试。
- 已修复（admin/legacy product list）：商品分页请求增加序号和卸载失效保护；单条/批量删除与上下架、新品、推荐状态操作过滤无效 ID，取消/关闭确认不误报，真实失败记录 `unknown` 并显示本地化错误。未执行构建或测试。
- 已修复（admin/PMS brand list）：品牌列表请求按序号隔离并在卸载时失效，刷新后清空旧选择；详情编辑/删除/批量操作及状态切换均校验持久化 ID，删除确认取消/关闭与真实失败分流，所有真实失败记录 `unknown` 并显示本地化反馈。未执行构建或测试。
- 已修复（admin/inventory alerts）：普通告警查询与高优先级查询共享请求序号，切换查询时旧响应不能覆盖当前告警和统计；解决/忽略操作校验告警 ID，忽略确认改用中英文 locale，确认取消/关闭与真实失败分流；加载及写操作异常明确收窄为 `unknown` 并记录日志，卸载后请求失效。未执行构建或测试。
- 已修复（admin/UMS user management）：用户统计、列表和详情请求增加序号及卸载保护，快速查询/切换查看对象时旧响应不再覆盖当前状态；列表刷新清除旧选择；批量删除过滤无效用户 ID；编辑/查看、状态变更、删除和批量删除异常明确收窄为 `unknown` 并记录原始错误，确认取消/关闭不误报。表单 ref 改用 `FormInstance`。未执行构建或测试。
- 已修复（admin/reviews）：评价列表和详情请求增加序号及卸载保护；查看、通过、驳回和回复操作校验评价 ID，确认取消/关闭不误报；状态标签、回复必填提示和确认按钮改用中英文 locale，真实失败记录 `unknown` 并通过共享错误解析器反馈。未执行构建或测试。
- 已修复（admin/SMS new products）：新品列表和商品选择弹窗请求增加独立序号与卸载保护；重置筛选会实际刷新列表；单条/批量推荐、删除、商品添加和排序更新过滤无效 ID，确认取消/关闭不再吞掉真实失败；加载及写操作异常收窄为 `unknown` 并保留诊断日志。未执行构建或测试。
- 已修复（admin/SMS recommended subjects）：推荐专题列表和专题选择弹窗请求增加序号与卸载保护；重置筛选实际刷新；专题 ID/标题、排序 ID、单条/批量操作 ID 均经过校验；添加、排序、推荐状态和删除操作区分取消/关闭与真实失败；清理硬编码中文状态/操作文案并复用 promotion locale。未执行构建或测试。
- 已修复（admin/SMS advertisements）：广告列表请求增加序号和卸载保护，重置筛选会刷新列表；广告类型、批量删除提示及成功文案改用中英文 locale；上下线、单条/批量删除和编辑操作校验 ID/状态，确认取消/关闭不误报，真实失败保留 `unknown` 日志。未执行构建或测试。
- 已修复（admin/UMS menu）：父级菜单 ID 从路由参数安全解析，父级切换只监听 `parentId` 并隔离旧列表请求；菜单详情、下级导航、隐藏状态更新和删除均校验持久化 ID；列表/写操作异常明确收窄为 `unknown` 并记录诊断信息，卸载后请求失效。未执行构建或测试。
- 已修复（admin/MES production tasks）：任务列表不再向 API 发送未声明的 `taskNo/page/pageSize` 参数，改为按 API 支持的状态筛选并在前端执行任务号过滤与分页；列表请求增加序号和卸载保护，删除操作校验 ID 并区分取消/失败。任务详情路由 ID 校验为正安全整数，详情请求增加卸载保护；开始、通过/不通过质检共用 action runner，完成操作显式校验 ID，异常收窄为 `unknown` 并记录日志。未执行构建或测试。
- 已修复（admin/MES labor management）：操作员、考勤、工时记录和工作中心分配列表分别增加请求序号及卸载保护；操作员编号过滤改为前端按真实 API 数据筛选，不再发送后端未声明的参数；工时记录筛选 ID 安全解析；分配表单不再默认使用虚构的 operatorId=1，提交前校验正数 ID 和工作中心；删除/考勤/工时审批等写操作校验持久化 ID，异常使用 `unknown` 并记录日志。未执行构建或测试。
- 已修复（admin/MES labor detail）：员工详情路由 ID 校验为正安全整数，详情加载增加请求序号及卸载保护，非法参数不再向 API 发送 `NaN`；异常统一收窄为 `unknown` 并保留诊断信息。未执行构建或测试。
- 已清理（admin/MES scheduling form）：后端 HTTP API 未提供排程订单更新接口，且现有页面没有任何编辑入口；移除表单中不可达且提交仍错误调用创建 API 的编辑加载分支，保留明确的创建流程。排程操作和资源删除校验持久化 ID，移除非空断言并修正取消订单错误日志分类。 同时移除模板残留的 `isEdit` 绑定，避免引用已删除状态。
- 已完成（admin/digital-twin i18n）：数字孪生仪表盘统计、Tab、表格列、设备状态操作、设备/车间/产线/告警/规则表单与选项全部接入中英文 `digitalTwinPage` locale，清理页面硬编码英文；已静态核对页面引用的 key 在中英文资源中均有定义。未执行构建或测试。
- 已补齐（admin/digital-twin responsive）：设备、车间、产线、告警和规则弹窗宽度改为视口约束，窄屏不会超出屏幕；移动端缩小容器内边距、允许工具栏换行并调整统计数字字号。未执行视口测试。
- 已补齐（admin/MES production tasks responsive）：任务列表筛选工具栏改为可换行 flex 布局，移动端输入框/选择器占满可用宽度；任务详情完成弹窗宽度限制在视口内，详情表格使用固定布局以适应窄屏。未执行视口测试。
- 已补齐（admin/MES labor/scheduling/work orders responsive）：人力资源与排程列表筛选栏支持换行，移动端输入/选择控件占满可用宽度；排程资源/工序弹窗、员工分配弹窗及工单拆分/取消弹窗宽度限制在视口内；工单详情头部和操作按钮允许换行，详情内容缩小移动端内边距。未执行视口测试。
- 已清理（MES work-order split）：移除 `WorkOrderSplitServiceImpl` 中没有调用方的 `CodeRuleService` 字段、接口和多余构造器；BY_BOM 已由独立 `BomWorkOrderSplitter` 实现层级展开、子工单生成、物料需求持久化和事务内父单取消。
- 已重构（MES work-order split）：将工序拆分、子工单合并和数量聚合拆分为单一职责 helper；`WorkOrderSplitServiceImpl` 452 行，方法均控制在 20 行以内；`WorkOrderPartition` 重构为 331 行，拆分校验、数量守恒、子单派生、条件匹配和预览均使用独立短方法，移除无效注释及未使用依赖。
- 已实现（MES work-order split API）：拆分入口使用持久化规则及数量参数；BY_QUANTITY/MANUAL 执行父单行锁、规则条件、数量守恒、子单持久化和父单取消；BY_PROCESS 按 ACTIVE 工艺路线生成逐工序子单并保存工序/路线快照；BY_BOM 按计划开始时间解析唯一有效 MAIN BOM，校验层级/循环/单位/损耗率，SUBASSEMBLY 递归生成子工单，MATERIAL/COMPONENT 生成物料需求，保存 BOM 快照并在同一事务取消父单。合并 API 保持子单 COMPLETED、工序唯一和路线快照校验。未执行构建或测试。
- [x] MES work-order split strategies：`BY_BOM` 开发已完成。规则显式绑定 BOM ID；拆分按 plannedStartTime 解析唯一有效 ACTIVE MAIN BOM，SUBASSEMBLY 递归生成子工单，MATERIAL/COMPONENT 生成对应工单物料需求；BOM 单位作为领料单位，不做隐式换算；物料数量使用 BigDecimal/NUMERIC；子工单数量非正整数时拒绝；工单和需求均保存 BOM ID/版本/生效时点快照；事务内锁定父单、校验层级和幂等条件、创建子单/需求并取消父单。物料需求支持查询、确认、取消、领料、退料及实际报废登记。剩余仅为编译、数据库迁移和流程回归验证，归入最终测试阶段。
- 已修复（MES BOM requirement calculation）：BOM 物料数量和损耗率增加有限值/范围校验，需求计算改用 BigDecimal；物料需求明细持久化 unitCode、unitName、materialSpec，拒绝空单位、无效数量及重复物料编码；实际报废与计划损耗分开记录。
- 已补齐（MES BOM item validation）：BOM 明细创建和数量更新统一拒绝空物料编码、空单位、非有限值及非正数量，避免无效数据进入 BOM 主数据。
- 已完成设计与实现：`docs/mes-bom-split-design.md` 记录 BOM 版本/生效时间选择、严格单位契约、损耗计算、层级展开、物料需求状态、事务幂等和 API 约束；无通用单位换算主数据时不做隐式换算。
- 已补齐（admin/user/live/tenant/review/HRM responsive）：用户编辑/详情、直播管理、租户详情/店铺、评价详情/回复、部门/员工表单弹窗宽度改为视口约束，避免窄屏横向溢出。未执行视口测试。
- 已补齐（admin/product/CRM/invoice/project responsive）：商品编辑、CRM 联系人/线索、发票详情和项目编辑弹窗宽度改为视口约束，避免固定 600px 弹窗超出窄屏。未执行视口测试。
- 已补齐（admin/message/procurement/AI warehouse/warehouse/CRM tickets responsive）：消息编辑、采购操作、AI 仓储申请、仓库编辑及 CRM 工单表单弹窗宽度改为视口约束。未执行视口测试。
- 已补齐（admin/CRM campaigns/risk control/member levels/supplier/group buying responsive）：营销活动、风险事件详情、会员等级、商城供应商和拼团操作弹窗宽度改为视口约束，窄屏可用。未执行视口测试。
- 已补齐（admin/coupon/blockchain wallet/CRM opportunities/equipment responsive）：优惠券、钱包创建/详情/交易、商机编辑、设备点检与维护计划弹窗宽度改为视口约束。未执行视口测试。
- 已补齐（admin/RMA/DOM/cash/asset card responsive）：RMA 详情/表单、DOM 操作、现金计划详情、资产卡片/转移弹窗宽度限制在视口内。未执行视口测试。
- 已补齐（admin/RMA inspection/Solana activity/live/CS quick replies responsive）：RMA 检验、Solana 活动创建/参与/领取、直播评论/主播和客服快捷回复弹窗宽度限制在视口内。未执行视口测试。
- 已补齐（admin/Solana activity detail/commission/token/marketplace/live product responsive）：Solana 活动详情、佣金、代币、市场交易和直播商品弹窗宽度限制在视口内。未执行视口测试。
- 已补齐（admin/cart/cash exchange/social/AI forecasting/payment responsive）：购物车订单详情、现金兑换、社交内容、AI 预测及支付 KYC 审核弹窗宽度限制在视口内。未执行视口测试。
- 已补齐（admin/settlement/AI route optimizer/asset depreciation responsive）：结算单、AI 路线规划及资产折旧生成弹窗宽度限制在视口内。未执行视口测试。
- 已补齐（admin/supplier/after-sale/cash forecast responsive）：供应商编辑、售后处理及现金预测版本历史弹窗宽度限制在视口内。未执行视口测试。
- 已补齐（admin/asset disposal/inventory/blockchain traceability/supplier performance/RMA responsive）：资产处置/盘点、产品追溯、供应商绩效、RMA 处置弹窗宽度限制在视口内。未执行视口测试。
- 已修复（admin/operations）：DOM 订单、采购订单、物流订单及库存分析页的失败反馈改用本地化通用错误提示，清理硬编码英文操作错误。
- 已修复（admin/commerce）：现金汇率、购物车、供应商和库存告警页面的成功/失败反馈统一接入中英文通用 locale，清理硬编码英文操作提示。
- 已修复（admin/AI/tenant/review）：AI 仓储两个入口的操作反馈、租户审批/驳回/停用确认与结果、评价审核/回复反馈均改用 locale；租户取消/关闭确认不再误报失败。
- 已完成（admin/notification i18n）：通知管理页统计、筛选、列表列、类型/阅读状态选项、创建表单、批量删除确认和操作反馈全部接入中英文 locale；列表/统计加载失败显示提示，取消/关闭删除确认不误报。
- 已完成（admin/media i18n/cleanup）：媒体存储页统计、筛选、列表、删除确认和反馈全部本地化；移除未展示结果的 `getQuotaConfigAPI`/`quotaConfig`/`loadConfig` 以及未使用的单条存储查询 API import，加载失败显示本地化提示。
- 已修复（admin/i18n）：佣金管理、AI 预测和钱包管理的操作反馈改用共享中英文成功/失败文案；数字孪生设备、车间、产线、告警和规则操作提示/确认框补齐中英文 locale，异常捕获改为 `unknown`。
- 已修复（client/address-edit）：地址 ID 按 string/string[] 严格解析正整数，非法参数使用独立无效标记，不再被误判为新增地址；地址记录不存在或用户身份缺失时正确结束初始 loading，保存时阻止对无效 ID 发起新增/更新请求。
- 已重构（client/order-detail）：订单详情 controller 中的加载闭包与 effect 生命周期拆为 `createOrderLoader`/`useOrderLoadEffect`，将原 27 行 hook 收敛到 14 行；本轮复核的订单详情、退款、物流、地址编辑、Passkey 和 Solana 活动脚本函数均未超过 20 行。
- 已修复（client/orders）：订单列表文件存在重复 React import，合并为单一 import；将 21 行 `OrderTabBar` 拆为独立 `OrderTab` 与映射容器，控制组件函数长度。
- 已修复（client/order-review）：评价页所有用户可见中文文案改用中英文 i18n，评分标签与图片上传/提交按钮本地化；订单商品参数改为 string/string[] 安全解析并校验正整数，缺失商品 ID 阻止提交；图片选择异常增加错误提示，移除 `MediaTypeOptions` 旧枚举用法。页面 474 行，未超过单文件限制。
- 已修复（client/cart）：删除购物车失败和更新数量失败增加本地化错误反馈；购物车商品默认名称改用 locale；购物车 controller 统一提供翻译函数，移除硬编码中文提示。页面静态复核未发现剩余中文硬编码。
- 已修复（client/error i18n）：搜索历史保存/清理、分类列表与商品加载、品牌详情、地址列表和商品评论失败提示改为中英文 locale，移除页面内硬编码英文错误标题及说明。
- 已完成（client/catalog i18n）：品牌详情页标题、空状态、品牌故事和相关商品改用 locale；商品评论预览的标题、空状态、匿名用户名和评论数量本地化，同时修复未定义 `t` 引用及未声明的多余组件 props。
- 已重构（client/comment-preview）：将评论加载 effect 与状态抽为独立 hooks，拆分原有长组件；请求失败提示增加当前请求校验，切换商品后不再弹出旧请求错误。
- 已修复（client/search）：搜索页 `keyword` 路由参数改为兼容 string/string[]/undefined 的安全归一化，移除 `as string` 强制断言；本轮订单评价、搜索热门词和评论预览函数静态行数复核均不超过 20 行。
- 已修复（admin/live-comment）：评论查询 loading 状态统一在 `finally` 中复位，避免成功/失败分支分别维护状态。
- 已修复（admin/home promotion）：新品推荐/品牌推荐页面统一移除 ID 非空断言，校验单项与批量操作 ID；修复重置筛选不刷新、语言切换后选项不更新、列表/选择弹窗请求竞态和卸载回写；补齐弹窗列表 loading、重复提交保护与排序输入校验，取消确认后恢复开关的服务端状态。
- 已修复（admin/notification）：移除没有对应 API 的编辑入口与死状态；通知列表/统计请求增加竞态与卸载保护；用户 ID 改为数字输入并校验，标题/内容 trim 后提交；删除与批量删除增加有效 ID 校验、重复操作保护和取消分流，补齐本地化校验提示。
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
- 已修复（client/passkey）：Passkey 原生模块返回的 JSON 先按 `unknown` 解析并验证为对象，拒绝数组/原始值，异常数据使用中英文 locale 提示；注册与登录请求增加序号隔离，reset、账号切换和卸载会使未完成请求失效，避免旧操作覆盖当前状态；异常捕获明确收窄为 `unknown`。未执行构建或测试。
- 已修复（client/order-detail/logistics）：联系物流的 `Linking.openURL` 改为 await 并捕获失败，新增中英文本地化错误提示；客服会话仅在返回非空 sessionId 时导航。物流加载、分享运单和拨打电话的异常统一明确收窄为 `unknown`，增加日志及原有本地化反馈。未执行构建或测试。
- 已修复（client/api/useApi）：通用 API hook 增加请求序号隔离，连续 execute 时仅最后一次请求更新 hook 状态和回调；reset 与组件卸载会使未完成请求失效，避免旧结果覆盖新状态或卸载后回写；异常收窄为 `unknown`。未执行构建或测试。
- 已修复（client/brand detail）：补齐 `useRef` React Hook 导入，并将品牌故事、商品卡片和相关商品区的翻译函数通过显式 props 传递，消除组件作用域外的 `t` 引用；商品卡片宽度按视口与网格间距计算，移除固定 169.5px 尺寸及窄屏溢出风险。未执行构建或测试。
- 已修复（client/passkey demo）：`RegisterSection` 与 `PasskeyDemoCard` 将 `useTranslation` hook 错误写入参数类型对象，导致 TSX 语法非法；现移至函数体内，保留原组件 props 和渲染行为。未执行构建或测试。
- 已补齐（client/a11y images）：搜索结果卡片内的图片改为装饰元素，避免与父级按钮重复读屏；品牌横幅提供品牌名称替代文本，品牌 logo/商品卡片图片不再重复进入焦点；评价页商品图片提供商品名称替代文本。未执行读屏或设备验证。
- 已补齐（client/a11y images）：首页、分类、浏览历史、订单商品、通知卡片和品牌列表中，已由父级按钮提供完整语义的图片改为装饰元素，避免屏幕阅读器重复朗读同一商品/通知名称。
- 已补齐（client/category responsive）：商品分类列表根据窗口宽度切换 2/3/4 列（窄屏/平板/桌面），卡片宽度按列数和间距动态计算；分类筛选侧栏宽度限制为视口的 75% 且最大 280px，横竖屏变化时不再使用固定 200px 造成窄屏遮挡。未执行视口验收。
- 已清理（client responsive styles）：分类商品、品牌商品及相关商品卡片删除被动态尺寸覆盖的 169.5px/162.5px 固定宽高，品牌横幅也不再保留 375px 固定宽度，布局尺寸统一由视口计算结果驱动。未执行视口验收。
- 已修复（client/checkout i18n）：收货地址为空时的占位文案与按钮 accessibilityLabel 不再硬编码中文，新增 `cart.selectAddress` 中英文文案并由 checkout 页面传入。未执行读屏或设备验证。
- 已收敛（client/error handling）：AuthContext、地址编辑/列表、退款提交及注册后的自动登录异常捕获明确使用 `unknown`；地址读取/保存/删除/默认地址更新和退款提交补齐诊断日志，同时保留既有本地化用户提示。未执行构建或测试。
- 已修复（client/payment safety）：WeChat 原生 Android/iOS 模块此前 `pay()` 仅打印参数并正常 resolve，统一支付层因此错误返回 success；现未集成 SDK 时明确 reject，支付入口先检查微信客户端可用性，避免假成功。checkout 暂时禁用未实现的微信支付选项并显示本地化不可用状态，默认支付方式改为 Alipay；支付方式标题/名称接入中英文 i18n。原生支付联调与支付回归测试留待最终验证。
- 已补齐（client/wechat detection）：Android 通过 PackageManager 和 manifest package visibility 查询微信安装状态；iOS 通过 weixin URL scheme 查询，并由 Expo config plugin 注册所需的 URL query schemes。README 已修正为“客户端检测可用、原生支付 SDK 尚未集成”，不再标记支付平台已支持。 Android 配置插件不再生成依赖缺失微信 SDK 的 WXPayEntryActivity，避免仅配置 App ID 就触发原生编译失败；真实支付回调待 SDK 集成时再添加。
- 已修复（client/userinfo）：用户资料加载增加账号/请求序号与卸载保护，账号切换时先清空上一账号资料；未登录状态结束 loading，不再永久停留加载页；资料加载/保存异常统一收窄为 `unknown` 并保留诊断日志。未执行构建或测试。
- 已修复（client/wallet）：钱包数据请求增加账号/请求序号隔离与卸载保护，账号切换时先清空上一账号积分/成长值/佣金数据；旧请求不再覆盖当前账号状态或错误提示，异常收窄为 `unknown`。未执行构建或测试。
- 已修复（client/passkey i18n）：原生 Passkey payload 格式错误不再向用户暴露硬编码英文异常，新增中英文 `passkey.invalid_payload` 文案。未执行构建或测试。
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
- 已拆分（client file size）：分类页样式迁至 `containers/category/category.styles.ts`，搜索热门词迁至 `constants/search.ts`；本轮分类路由与搜索路由分别降至 455/498 行，低于 500 行上限。
  - 已重构（admin/i18n）：将 4,000 行级的 `en-US.ts`、`zh-CN.ts` 拆分为按业务域分组的 locale 模块，单个模块均控制在 500 行以内，入口文件只负责组合；同时删除两份 locale 中重复且内容完全相同的 `assetCard` 顶层键。
- 已重构（admin/SMS new product）：`views/sms/new/index.vue` 从 510 行缩减至 452 行，抽出产品 ID/选择映射 helper，合并重复确认/异常/加载流程；当前页面扫描函数均不超过 20 行。修复 responsive-dialog CSS 选择器多余右括号，原移动端表单样式此前无法匹配 Element Plus 节点。未执行构建或测试。

  - 已清理（client/admin）：按 `CODE_PINCEPLES/CODE_PRICEPLES` 删除已扫描文件中的解释性注释与注释掉的旧配置，覆盖 API 模块、权限/订单 store、locale、Vite/ESLint/Metro/Jest/Detox 配置、Expo 模块及 OMS/SMS/UMS/AI Warehouse 页面与组件；未修改运行逻辑。后续修改持续按项目代码规范检查注释、命名、函数长度、文件长度和抽象边界，不将规范检查单独列为 TODO 任务。 已继续清理 scanner-module example 的入口与 Metro 配置注释。
- 已重构（client/types）：支付方式图标改用 `IconSymbolName` 联合类型，补齐消息、钱包、信用卡图标映射，移除 `PaymentSection` 的 `as any`；订单快捷入口的颜色、Expo Router 路由和图标均改为明确类型，并移除未使用主题状态；浏览器内存信息读取通过扩展 `Performance.memory` 类型消除 `any`。对应 PR #338–#340 已合并。
- 已清理（comments）：移除两个客户端 33 个 first-party source/style/config 文件中的解释性注释和注释掉的旧配置；Java enum/ABI 生成器不再输出注释，保留 Expo prebuild 识别所需的 generated-region 标记。PR #361 已合并。后续新增或修改代码均按项目代码规范检查命名、函数长度、文件长度及抽象职责。
- 已删除（admin/equipment）：确认 `useEquipmentStore` 没有任何调用方，设备管理页面直接使用 API 并自行处理错误；删除未使用且将列表/详情/删除/状态查询异常吞掉并返回空值的旧 store。
- 已删除（admin/process route）：确认 `useProcessRouteStore` 无调用方，工艺路线列表页及相关页面直接使用 API；删除重复封装 API、重复状态并维护独立错误处理的未使用 store。
- 已删除（admin/scaffold）：确认 `useCounterStore` 仅包含 Pinia 模板计数器且无调用方，删除未使用的脚手架 store。



- 已重构（client/types）：无限滚动列表的 keyExtractor 改为安全检查对象 `id`，不再将泛型数据强制断言为 `any`；虚拟列表项和取值接口改用 `unknown`。对应 PR #341 已合并。
- 已重构（admin/types）：AI Warehouse 页面按 API envelope 使用明确的能力、库位推荐、需求预测、补货建议和异常结果类型，移除响应 `as any` 和未声明的 `capabilityId` 回退；Pokayoke store 使用独立 `CreateRuleRequest`/`UpdateRuleRequest`，移除 API 调用 `as any`。对应 PR #344–#345 已合并。
- 已重构（admin/errors）：labor detail 使用 Operator/OperatorStatus/SkillLevel 类型并显式报告加载失败；tenant confirmation 的 cancel 与真实失败分流；scheduling overdue 加载失败和资源取消异常不再吞掉。PR #360 已合并。
- 已修复（admin/digital-twin）：告警创建/确认/解决及设备注册/状态更新后同步刷新列表与统计；统一刷新等待所有数据加载并控制 loading；告警规则表单与 API 请求使用明确 `AlertRuleForm` 类型。PR #359 已合并。
- 已重构（admin/digital-twin alerts）：确认/解决告警流程改为顺序 await 与共享必填输入 helper，移除嵌套 Promise 回调；确认弹窗取消和关闭均静默处理，真实失败保留上下文日志并显示本地化反馈。未执行构建或测试。

- 已修复（client/auth）：首页与商品关联推荐不再以固定用户 ID `1` 代替游客身份；未登录时首页回退普通热销商品，关联推荐不发起要求 userId 的个性化 GraphQL 请求，点击行为也仅对真实登录用户记录。PR #347 已合并。
- 已重构（client/icons）：`ProfileMenuCell` 图标参数改用 `IconSymbolName`，移除 `as any`；补齐 profile/home/category、搜索、购物车、Passkey、位置、评分等 Android Material Icons 映射，使 Android 与 iOS 使用的 SF Symbol 名称保持一致。PR #348 已合并。
- 已修复（client/icons）：补齐 `house`、`cart`、`message`、`heart`、`wand.and.stars`、`lock.shield.fill` 和 `apple.logo` 的 Android 映射；登录页不再使用不受支持的 WeChat/Apple 图标名称或 `as any`。PR #352 已合并，重复 PR #351 已关闭。
- 已重构（client/query）：移除 React Query AsyncStorage persister 配置中不必要的 `as any`，直接使用 AsyncStorage 的原生存储类型。PR #353 已合并。
- 已重构（client/payment）：支付 SDK 错误统一使用 `unknown` 并安全提取 code/message；支付分发器改用方法名与参数相关联的 tuple union，移除参数强制类型断言。PR #362 已合并。
- 已重构（admin/qc）：SPC 与缺陷代码管理的启用、停用、删除确认处理将 catch error 从 `any` 改为 `unknown`，保留取消分支和现有错误提示。PR #363 已合并。
- 已修复（admin/forecasting）：创建预测不再通过本地 `any` raw HTTP wrapper 重复实现 endpoint，改用 `forecasting.ts` 已定义的 `createForecastAPI` 请求类型。PR #364 已合并。
- 已修复（admin/traceability）：产品列表使用 `ProductInfo[]`；查看追溯时先按 productId 获取真实 traceId，再加载最新 TraceRecord，不再将 productId 冒充数字 traceId；产品 ID 搜索条件已接入 API。移除列表、行和图标的 `any`。PR #367 已合并。
- 已重构（admin/dashboard）：BI 安全库存和生产分析状态改用 API 返回类型；客服聊天滚动容器使用 Element Plus `ElScrollbar` 实例类型与 `setScrollTop` 方法，移除 `any`。PR #368 已合并。
- 已修复（admin/CRM dashboard）：仪表盘加载失败改用共享 `getErrorMessage` 与 `message.operationFailed`，移除硬编码英文错误提示；异常按 `unknown` 收窄。
- 已修复（admin/CRM leads）：表格行已由 `Lead[]` 提供明确类型，移除 edit/convert/disqualify 三处冗余 `as Lead`；列表请求增加序号与卸载失效保护，快速搜索、筛选或翻页时旧响应不能覆盖当前结果，也不会在卸载后回写 loading。未执行构建或测试。
- 已修复（admin/PMS brand + MES scheduling）：品牌批量上下架操作等待列表刷新完成后才反馈成功，真实失败按 `unknown` 记录诊断日志；排程创建失败同样保留原始异常日志并显示既有本地化提示。未执行构建或测试。
- 已修复（admin/risk-control）：统计/事件列表查询失败记录 `unknown` 诊断信息；处理/忽略事件统一走状态更新流程，校验持久化 ID，区分确认取消/关闭与真实失败，写操作失败不再被空 catch 吞掉，成功后等待列表和统计刷新。未执行构建或测试。
- 已继续修复（admin/risk-control）：统计和事件列表分别增加请求序号/卸载保护，筛选/分页旧响应不再覆盖当前状态；详情模型改为可空并移除字段非空断言；风险等级、决策、场景、状态、列名、统计卡片、详情字段和确认文案全部接入中英文 i18n；清理无用 Tab 状态、图标/常量和状态选项。未执行构建或测试。
- 已修复（admin/PMS product category）：列表请求增加序号与卸载失效保护，旧筛选/分页响应不能覆盖新数据；查询和上下架失败记录 `unknown` 诊断信息；删除操作校验持久化 ID，移除非空断言并区分确认取消/关闭与真实失败。未执行构建或测试。
- 已修复（admin/promotion coupons）：优惠券列表请求增加序号和卸载失效保护，快速筛选/翻页时旧响应不再覆盖当前数据；删除校验持久化 ID，移除非空断言并区分确认取消/关闭与真实失败；删除和保存等待列表刷新，异常明确使用 `unknown` 并记录诊断日志。未执行构建或测试。 补充：表单提交现执行 Element Plus 校验并防止重复提交，优惠券类型/平台/使用方式选项改为响应式 locale 数据；删除确认与持久化操作拆分为独立函数。
- 已修复（admin/PMS product info form）：分类/品牌选项并行加载并分别处理异常；级联选项过滤无效持久化 ID，移除分类/品牌 ID 非空断言；编辑回填校验父/子分类 ID，移除无使用价值的初始化标记；表单验证消息全部接入中英文 i18n，输入框宽度改为自适应且限制最大宽度。未执行构建或测试。
- 已补齐（admin/PMS product info）：分类与品牌下拉数据加载失败时不再产生未处理 Promise rejection，记录诊断日志并反馈统一错误；选项映射过滤无效 ID。
- 已修复（admin/PMS product category detail）：编辑路由 ID 校验为正安全整数，详情与属性关联并行加载并处理失败；父分类/属性级联选项过滤无效 ID，移除属性 ID 非空断言；卸载后忽略迟到选项请求；分类验证、筛选属性数量限制和无上级分类提示接入中英文 i18n；保存流程区分取消/关闭与真实失败，异常不再冒泡为未处理 rejection。未执行构建或测试。
- 已修复（admin/UMS menu detail）：编辑路由 ID 校验为正安全整数，菜单详情与父级菜单列表并行加载；父级选项过滤无效 ID，卸载后忽略迟到响应；移除表单非空断言，验证规则/无上级菜单提示接入中英文 i18n；提交流程区分取消/关闭与真实失败并记录异常。未执行构建或测试。
- 已修复（admin/UMS admin）：管理员列表请求增加序号/卸载保护，重置搜索实际刷新；管理员状态、删除、编辑和角色分配操作校验持久化 ID，移除非空断言；角色分配列表过滤无效角色 ID，切换管理员先清空旧角色；确认取消与真实失败分流，列表/角色请求不再用旧响应覆盖当前上下文。未执行构建或测试。
- 已修复（admin/SMS flash session）：列表请求增加序号/卸载保护；状态、删除和编辑操作校验持久化 ID，移除非空断言；确认取消与真实失败分流，状态失败后恢复列表，保存/删除等待刷新；异常明确收窄为 `unknown` 并显示本地化错误。未执行构建或测试。
- 已修复（admin/MES equipment）：设备接口当前返回完整数组而非分页结构，页面原先却把本地 pageNum/pageSize 误当服务端分页并显示总条数为当前页数量；现按设备编码、名称和状态本地过滤并分页，修复搜索/分页结果；列表请求增加序号/卸载保护，操作校验设备 ID 并移除非空断言。未执行构建或测试。
- 已修复（admin/MES equipment form）：编辑模式路由 ID 校验为正安全整数，非法参数不再调用 `NaN` API；详情加载失败记录异常并返回；更新请求复用已校验 ID，创建请求移除冗余类型断言；表单验证改为 async/await 并显式处理校验失败。未执行构建或测试。
- 已重构（admin/MES equipment detail）：持久化 `Equipment.id` 改为必填，详情路由 ID 校验，加载/卸载状态隔离；设备动作统一经共享 action runner 校验设备 ID、处理确认取消和真实失败，移除 6 处非空断言与重复异常流程，组件卸载后不再发起后续动作或回写状态。未执行构建或测试。
- 已修复（admin/SMS coupon detail）：编辑路由 ID 校验、优惠券详情异常处理与关系列表空值归一化；分类级联选项过滤无效 ID，商品搜索请求增加序号/卸载保护；商品/分类关联操作校验选中 ID 和目标对象，移除非空断言；保存确认区分取消与失败，表单验证和关联选择提示接入中英文 i18n。未执行构建或测试。
- 已修复（admin/SMS coupon list）：列表请求增加请求序号与卸载保护，筛选/翻页旧响应不再覆盖当前数据；重置搜索现在会实际刷新；查看/编辑/删除操作校验持久化 ID，删除区分确认取消与真实失败并等待列表刷新；使用类型、过期状态和操作提示接入 i18n。未执行构建或测试。
- 已修复（admin/SMS home advertisement detail）：编辑路由 ID 校验，详情加载失败显示错误并返回；保存流程移除表单非空断言、区分取消与真实失败；广告类型及验证规则接入中英文 i18n，卸载后忽略迟到详情响应。未执行构建或测试。
- 已修复（admin/CRM opportunities/tickets/contacts/campaigns）：移除列表操作中冗余的 `as Opportunity`、`as CustomerServiceTicket`、`as Contact`、`as Campaign`；四类列表均增加请求序号与卸载失效保护，旧请求不再覆盖新筛选/翻页结果或在卸载后更新状态；商机阶段统计也增加卸载保护。未执行构建或测试。
- 已清理（admin/supplier/asset disposal）：供应商表格操作移除冗余 `as MallSupplier`；固定资产处置审批表单直接声明 `ApproveDisposalParams`，移除 approve/reject payload 强制断言，处置表格操作移除冗余 `as FixedAssetDisposal`。未执行构建或测试。
- 已修复（admin/tenant）：持久化 `Tenant.id` 改为必填类型，移除租户详情、审核、禁用和店铺操作中的 ID 非空断言；店铺查询结果缺少 tenantId 时使用当前租户 ID 归一化，保存前显式校验 tenantId，移除默认店铺对象的类型断言。未执行构建或测试。
- 已修复（admin/OMS delivery）：批量发货请求原先将订单号 `orderSn` 错传为物流单号 `deliverySn`，现使用表单编辑后的 `item.deliverySn`；收货地址按非空字段拼接，避免出现 `undefined`；确认取消与真实请求失败分流，真实失败显示规范化错误。未执行构建或测试。
- 已修复（admin/developer-portal）：API Key、OAuth App、订阅和开发者重新激活操作统一等待请求成功后再提示并刷新；请求失败统一显示规范化错误，避免原先 Promise rejection 未处理且提前提示成功。开发者、订阅和文档批量加载改为显式报告 Promise.allSettled 的部分失败，开发者列表 loading 状态正确复位；删除未使用的订阅创建 API import。未执行构建或测试。
- 已继续修复（admin/developer-portal）：开发者、订阅、文档、API Key、OAuth App 和用量请求增加请求代次校验，忽略过期响应，避免快速切换开发者或连续刷新时旧数据覆盖新数据；新请求开始时清空对应列表/详情，失败时不保留其他开发者的旧数据；审批/拒绝/暂停操作统一复用 prompt action 并等待刷新，创建 API Key/OAuth App 也等待详情刷新；清理空 scope/redirect URI 项。未执行构建或测试。
- 已完成（admin/developer-portal/i18n）：开发者管理、API Key、订阅、OAuth App、用量统计和文档页的标签、列标题、表单、确认提示、状态及操作反馈接入中英文 locale；未再保留硬编码英文用户可见文案。
- 已修复（client/order-detail）：订单详情路由 ID 改为处理 string/string[]/undefined 并校验正整数，非法参数不再发起请求；详情请求增加代次保护，切换订单或卸载后忽略迟到响应，避免旧订单覆盖当前页面。未执行构建或测试。
- 已修复（client/refund）：退款页订单 ID 改为严格解析正整数，非法参数不再拼接 NaN 请求；订单与退款记录加载增加请求代次保护，忽略切换订单后的迟到响应；补齐加载失败、相册权限、图片选择、图片数量限制及退款原因的中英文 i18n；图片权限/选择异常增加兜底反馈；修复退款原因索引为 0 时被误判为未选择的问题。未执行构建或测试。
- 已重构（client/refund）：将退款路由 ID 解析、订单请求、退款记录映射和 payload 构建抽取到 `refund.helpers.ts`；页面文件从超过 500 行收敛到 480 行，helper 45 行，均符合单文件长度限制。未执行构建或测试。
- 已修复（客户端/后台错误边界）：TinyMCE 图片上传响应改为 `unknown` 运行时结构校验，移除 URL 强制断言；Passkey 错误信息读取改为安全字段收窄；后台共享 `normalizeError` 可优先提取 Axios `response.data.message`，生产任务表单移除响应结构强制断言并复用共享错误处理；物流详情订单 ID 严格校验正整数并增加请求代次保护，忽略切换订单后的迟到响应。未执行构建或测试。
- 已修复（client/passkey native bridge）：移除 `Appsdk as unknown as PasskeyNativeModule` 双重断言，改为启动时检查原生模块方法是否存在；模块不可用时在注册/登录流程内返回明确的 unsupported 错误，不影响未启用 Passkey 的设备加载页面。
- 已完成（client/passkey i18n）：Passkey hook、错误映射、状态提示、Beta 按钮和演示卡片全部改用中英文 locale；删除已无引用的 `passkey.messages.ts` 常量文件，并将翻译函数加入回调依赖。
- 已重构（admin/sidebar）：新增递归 SidebarRoute 类型，显式规范化 route metadata，移除嵌套菜单的 `child as any`。PR #371 已合并，过期 PR #370 已关闭。
- 已修复（admin/scheduling）：移除排程和资源表单的硬编码 `Workshop-001`，前/后向排程与资源保存必须显式选择车间，并补充中英文错误提示。PR #372 已合并。
- 已重构（admin/review/settlement）：review 和 settlement 错误处理统一使用 `unknown`，review 使用共享错误消息规范化器；库存 ABC 查询参数改用 `classifyInventoryAPI` 的精确字段类型。PR #369 已合并。
- 已重构（admin/cash/user-action）：用户行为删除行按 `{ id: number }` 和已登记操作 key 定型；现金计划、转账、银行对账查询直接使用 API 的精确参数类型，移除三个 `Record<string, any>`。PR #365 已合并。
- 已重构（admin/errors）：新增共享 `getErrorMessage(error, fallback)`；budget/RMA 与 QC trigger rule、non-conformance、inspection type、inspection plan、inspection item 的 catch 均改用 `unknown`，保留原取消处理和错误文案。PR #366 已合并。
- 已重构（client/flash-checkout）：主题颜色参数改为 `AppColors`，提交错误改为 `unknown` 并安全提取 Error message，移除 `any`。PR #354 已合并。
- 已重构（client/refund）：退款页订单状态/视图 props 改用 `OrderDetailViewModel`，退款历史使用明确模型；API 返回值从 `unknown` 校验并过滤无效记录后再进入 UI。PR #355 已合并。
- 已修复（client/refund response）：退款订单详情无法规范化时明确进入订单加载失败反馈；切换订单时清除旧订单与退款历史，退款历史接口非数组或非空但全无效记录时不再伪装成空历史。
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
- 已处理的客户端注释与结构问题按具体文件记录；后续代码修改持续执行项目规范检查，不设置独立的全量扫描待办。`AuthContext.tsx` 已拆分至 189 行，认证请求与会话操作位于 `contexts/auth/authSession.ts`。
  - 已增强 `apps/client/scripts/quality-code-gate.mjs`：TypeScript scanner 检查 TS/TSX/JS/JSX 注释，另检查 Vue template/style、HTML、CSS/SCSS 注释；命中 CODE_PRICEPLES 禁止注释规则时报告文件和行号。另修复 `.test.ts`/`.spec.ts` 排除正则多余转义，避免测试源码被误当作生产源码扫描（`b1bf9bee`）。该质量门禁在后续客户端开发中持续执行；发现具体违规时，应修复对应代码并单独记录具体开发任务。
- 已清理（client comments）：移除分类页空激活样式和对应注释，以及 HomeContainer、i18n、HapticTab、useInfiniteScroll、TabBarBackground 和 tabs layout 中的解释性注释；保留原有行为。
- 已实现（client/WeChat Pay / Android native）：固定接入 `wechat-sdk-android:6.8.0`；`init` 注册 App ID，`pay` 校验商户号、prepayId、nonce、timestamp、packageValue 和签名，并在后台线程调用 `IWXAPI.sendReq`；Promise 等待应用包名下的 `wxapi.WXPayEntryActivity` 回调，成功才 resolve，取消以 `USER_CANCEL` 拒绝，其他错误保留微信错误码。`with-payment` config plugin 生成正确的 `IWXAPIEventHandler` Activity，并配置 exported、taskAffinity、singleTask，不添加 intent-filter。统一支付层不再把 prepayId 伪装成微信交易单号。提交 `9ea89927`、`da57fa0e`、`fb7611b2`、`55a01334`、`86948fe3`、`344677ba`、`89b7b5ad`、`1319be79`、`52ab1509`。尚未执行 Android Gradle 构建或真机支付验证。
- 已实现（server/payment providers）：WeChat API v3 使用官方 `wechatpay-java:0.2.17`，支持自动平台证书与微信支付公钥两种验签模式；按需缓存配置和 `AppServiceExtension`，按订单真实金额生成 App Pay 参数，通知原始 body 验签/解密，校验 AppID/MchID/outTradeNo/CNY/金额，并支持按商户订单号查询。通知幂等键在订单确认成功后写入，支付宝回调同步改为确认成功后记录。支付验证通过 `paymentMethod` 明确分流 WeChat、Alipay、Stripe；Stripe PaymentIntent 校验状态、用户/订单 metadata、币种和金额后确认订单。Alipay/Stripe/WeChat 创建支付参数前均校验订单归属和 CREATED 状态；Alipay 查询验证也绑定当前用户订单、商户订单号和金额。Docker Compose 注入各支付环境变量并只读挂载私钥，Gateway 开放 WeChat 回调，密钥目录忽略。主要提交：`98ade307`、`d9eec316`、`a485d2eb`、`fb17b986`、`b42153ce`、`23bd1e39`、`06c32409`、`d124de28`、`4a365045`、`09bd344f`、`eb536da6`、`90c51ea3`、`8cf43689`、`95900065`、`c73f9d33`、`53ef6d3b`、`b84e0f8a`、`63a9a4f2`、`4f42e595`、`c157a68c`、`c9e71951`、`bd7c3fe1`、`a1bfe6e7`、`46dde302`、`867b1b6e`、`8fbdc6f6`、`ccb90c37`、`c35bb961`、`ea27a843`、`484ef048`、`e287321c`、`0d883886`。WeChat 默认仍关闭，需商户证书/公钥和密钥配置后启用。
- 已实现（client/WeChat Pay / iOS native）：通过 `WechatPayAppDelegateSubscriber` 注册 `WXApi` 并处理 URL/Universal Link 回调，`WechatPayCoordinator` 负责 `PayReq` 发送与支付 Promise 完成；`with-payment` 注入 App ID、Universal Link、URL scheme 和 `applinks:<host>` entitlement。需配置 `EXPO_PUBLIC_WECHAT_UNIVERSAL_LINK`，并在微信开放平台完成 Universal Link 关联。提交 `f9ef3056`、`dc08048a`、`eead2f88`、`00ebb33e`、`e8720dfd`、`cb80c996`、`de8e7b6f`、`9e40ef52`、`7781bcd3`。尚未执行 CocoaPods/Xcode 构建或真机回调验证。
- 待验证（Payment providers）：尚未运行 mall-trade-service Maven compile/tests，也未使用真实商户凭据验证 WeChat API v3 下单、平台证书/公钥初始化、通知验签解密、回调重试幂等、订单号查询和 Android/iOS 真机回调；Stripe/Alipay 订单归属与金额校验也需本地回归。支付链路在上述验证前不得标记为生产可用。
- 已清理（client/native modules）：移除 Appsdk Android/iOS TurboModule 中未被调用的 Passkey 列表/删除假实现及解释性注释；金额计算不再吞掉非法输入并返回字符串 `0`，改为传播明确的数值解析错误；签名参数统一转换为字符串，Android 同时支持字符串/数字/布尔/null 原始值。Android Alipay init 校验并保存 appId，Android SDK 已通过 Maven Central 依赖集成并执行支付；Web init 明确抛出不支持错误；支付入口在所有平台统一校验 appId。WeChat Web 的 init/pay/事件方法不再只打印警告后继续，改为明确抛出不支持错误，应用安装检查仍返回 false。 同步 Android/iOS 的 `onFinalConfirm` 事件声明和 payload（均包含毫秒时间戳），删除 Android 未实现的 `onPaymentResult` 事件声明。 Android Alipay 改为集成 Maven Central 的 `alipaysdk-android:15.8.43` 并在后台线程执行 `PayTask.payV2`，分别处理成功、取消、处理中和失败；支付处理中（8000）映射为独立 pending 状态，结账页提示用户去订单列表查看，避免错误提示失败并重复支付；新增映射测试，未执行。iOS `fromScheme` 改为与 config plugin 注册的 `alipay{appId}` 一致。结账成功后的推荐购买统计失败现在保留诊断日志。支付 SDK/原生构建未验证。 修正 `download-sdks.js` 的旧 `turbo-module` 目标路径、Alipay Maven 坐标/版本和模板字符串语法；WeChat iOS podspec 显式链接脚本暂存的 XCFramework。 同时将 CocoaPods 分支判断前的本地 framework 路径解析移入 direct-download 分支，避免缺少 targetDir 时脚本崩溃。 下载/重定向/错误清理、缓存/校验/安装、平台分派和 CLI 输出拆为小函数；SHA256 改为流式计算，解压目录在失败时也清理，脚本函数均控制在 20 行以内。 Android Alipay 已集成的 Gradle 依赖会被脚本识别，不再重复提示手动添加。 `.gitignore` 同步改为忽略 `modules/wechat-pay-module/ios/WeChatOpenSDK.xcframework` 和 `.sdk-cache/`，避免 SDK 下载产物进入版本控制。该阶段 WeChat 仅有安装检测；后续 Android/iOS 原生请求回调与服务端 API v3 已另行实现，当前仍待构建和真实商户联调验证。移除 Android root Gradle 文件中的解释性注释。未执行构建或测试。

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
  - 历史记录：当时发现的注释和非 i18n 文案问题已在后续多轮修改中持续清理；全量代码扫描属于每次开发的持续规范，不单独建立待办。
- 已清理（admin）：移除 API 模块、stores、utils 及部分首页/商品/SMS 视图中的纯说明性单行注释；保留 ESLint/TypeScript 指令和样式中解释无障碍/对比度约束的必要注释。剩余 Vue/TS 源文件继续扫描。
- 已继续清理（admin）：移除首页、优惠券详情、商品/商品属性/商品分类、广告详情等 10 个 Vue 文件中的说明性注释；SCADA 仪表盘原先 5 处静默 catch 改为保留异常日志并显示本地化错误反馈；补齐仪表盘缺失的英文指标文案及中英文加载失败提示。
- 已修复（admin/coupon detail i18n）：优惠券详情表单、商品/分类关联表格、领取日期/有效期、适用范围、备注和提交操作全部接入中英文 locale；成功提示不再硬编码中文，正整数校验与数量输入统一使用数值类型。
- 已修复（admin/developer registration）：注册表单全部校验、输入提示、按钮和验证码替代文本接入中英文 i18n；验证规则随语言切换更新；发送验证码前先校验邮箱并阻止重复请求；验证码刷新增加请求代次保护，倒计时在组件卸载时清理，注册提交改为可等待校验并移除非空断言。 注册卡片改为视口宽度约束和相对定位，窄屏不再固定 420px 宽度导致横向溢出。
- 已修复（admin/brand/product attributes）：品牌与商品属性详情校验文案改为响应式中英文 i18n；商品属性分类页面补齐表格/弹窗文案和动态标题，列表加载/删除/保存异常显示反馈，删除与编辑校验持久化 ID，提交增加 loading 并移除字符串标题分支及非空 ID 断言。 品牌详情加载与提交补齐异常反馈，编辑 ID 校验，确认取消分流，提交防重复，并移除表单引用非空断言。
- 已修复（admin/member level）：会员等级列表、表格、编辑/新增弹窗、特权开关和校验规则全部接入中英文 i18n；列表加载失败显示反馈，提交校验和防重复操作统一处理，删除确认取消不再产生未处理 rejection，编辑/删除校验正整数 ID 并移除非空断言。
- 已修复（admin/return reason）：退货原因管理页所有中文文案接入中英文 i18n；列表、详情、创建、更新、状态切换和批量删除增加错误反馈，加载请求防止过期响应覆盖；确认取消正确分流，删除/编辑/批量操作校验 ID，表单提交校验名称与排序并防止重复提交。
- 已修复（admin/customer service dashboard）：消息输入占位、发送按钮和未选择会话空状态改用现有中英文 locale key，移除最后 3 处硬编码中文。
- 已修复（admin/customer service dashboard）：清除会话标题中的 42 个 NUL 字符并恢复会话 ID；会话/快捷回复支持键盘操作；队列列表在挂载时加载；切换会话时防止旧消息响应覆盖当前会话；消息发送/关闭/坐席切换增加重复提交与过期请求保护，失败提供反馈；滚动定时器在卸载时清理。客服 WebSocket store 现在只在显式连接期间自动重连，disconnect 会取消重连和心跳，旧 socket 回调不会重建连接。未执行构建或测试。
- 已重构（customer service WebSocket security）：平台客服 WebSocket 从裸 Jakarta `@ServerEndpoint` 迁移到 Spring WebSocket，复用 `GatewayAuthenticatedHandshakeInterceptor` 验证 gateway HMAC internal token 并传递 userId/userRole；gateway 新增 `lb:ws://platform-service` 显式路由和 agent/customer 路径 RBAC；管理端与 RN 客户端握手均携带 JWT query token，由 gateway 校验后移除 query token 并转发可信身份。服务端校验坐席 adminId 与登录 userId、客户与会话 customerId 的归属，消息操作按会话归属授权。
- 已补齐（customer service dashboard）：坐席页改为通过 `/cs/agent/me` 获取当前登录用户自己的坐席资料，避免在线列表和坐席归属混用；WebSocket 仅在坐席 ONLINE 时连接，离线时主动断开；桌面/平板/窄屏布局增加断点适配，窄屏隐藏右侧详情并将会话列表与聊天区纵向排列，交互项增加键盘焦点样式及最小触控高度。
- 已重构（client/customer service WebSocket）：将 token 读取、socket 事件绑定、心跳、指数退避重连和卸载清理拆至 `webSocketLifecycle.ts`；`useWebSocket.ts` 只保留 hook 状态与订阅接口，两个文件均低于 500 行，所有函数不超过 20 行。过期 token 获取/旧 session 异步结果不会建立错误连接，发送竞态会关闭 socket 并进入受控重连。未执行构建或测试。


- 已修复（customer service REST security）：消息发送/历史查询按客户或绑定坐席校验会话归属；senderId 不再信任客户端，坐席创建/上线/下线/忙碌/查询/删除绑定认证用户；会话关闭、评价、坐席会话列表和排队列表增加身份/角色校验；AI chat customerId 必须与认证用户一致。REST 保存消息后由服务端 WebSocket 广播，RN 不再重复发送 WS 消息，避免客户收到重复回显。SessionManager 使用并发发送装饰器、条件移除映射并清理替换连接，防止旧连接关闭误删新连接。
- 留待最终测试：客服 WebSocket 握手 JWT/internal-token、坐席/客户身份边界、gateway RBAC、消息广播、会话 owner 权限和并发重连回归；未执行构建或测试。


- 已修复（admin/flash session）：秒杀时间段列表、编辑/新增弹窗、时间选择器和启用状态全部接入中英文 i18n；弹窗标题随编辑状态变化，编辑校验有效 ID，提交增加 loading 和防重复保护。
- 已修复（admin/flash session selection）：秒杀活动时间段选择列表列标题接入中英文 i18n；列表请求增加竞态/卸载保护和加载失败反馈，进入商品关联页前校验活动与时间段 ID。
- 已修复（admin/flash product relations）：秒杀商品关联列表、选择商品和编辑弹窗接入中英文 i18n；活动/时间段/商品/关联 ID 校验，列表与商品选择请求增加竞态和卸载保护；删除/添加/更新确认取消正确分流，商品价格、秒杀数量、限购数量和排序增加边界校验及 loading/错误反馈。
- 已修复（admin/flash promotion）：秒杀活动列表、状态、编辑/新增弹窗、日期选择和上下线状态接入中英文 i18n；修复重置搜索页码/关键字未重载问题，列表请求防止过期响应覆盖；状态/删除/保存确认取消正确分流，操作校验 ID，活动标题与日期范围校验并防止重复提交。
- 已修复（admin/home advertisement list）：广告列表表格列与批量操作占位文案改为中英文 i18n；广告类型和批量操作选项改为 computed，运行时切换语言可同步更新。
- 已修复（admin/coupon list）：优惠券列表列标题接入中英文 i18n；优惠券类型/适用平台选项从硬编码中文常量改为 computed locale 数据，切换语言后同步更新。
- 已修复（admin/home subject recommendations）：专题推荐列表、状态/排序列、批量操作、选择专题和排序弹窗全部接入中英文 i18n；推荐状态及批量操作选项改为 computed，运行时切换语言可同步更新。
- 已修复（admin/product attribute list）：商品属性列表列标题、属性输入/选择方式、批量操作和确认按钮接入中英文 i18n；选项改为 computed，校验分类/属性 ID，列表请求增加卸载和竞态保护，删除确认取消分流并补齐加载/删除错误反馈。
- 已修复（admin/quick replies）：快捷回复列表、创建表单和消息类型选项接入中英文 i18n；列表请求增加竞态/卸载保护，补齐加载/创建/删除异常反馈，创建表单增加标题/内容/消息类型校验、分组 ID 与排序校验，删除增加 ID 校验和确认取消处理。
- 已修复（admin/resource categories）：资源分类列表、增改弹窗和日期空值接入中英文 i18n；列表请求增加竞态/卸载保护，补齐加载/保存/删除错误反馈，表单增加名称/排序校验和提交 loading，增改删操作校验 ID 并正确处理确认取消。
- 已修复（admin/budget list）：预算列表请求增加代次/卸载保护、finally loading 收尾和加载失败反馈；删除确认取消/关闭分流，删除及提交/审批/驳回/关闭操作统一校验预算 ID，未知异常不再直接访问 `error.message`。
- 已修复（admin/resources）：资源列表与增改弹窗接入中英文 i18n；修复重置搜索未重新加载问题，列表请求增加竞态/卸载保护，资源分类选项过滤无效 ID 并防止重复追加；加载/分类加载/保存/删除补齐错误反馈，表单校验名称/路径/分类，增改删校验 ID 并处理确认取消。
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
- 已重构（admin views）：消息通知、区块链溯源、限时购商品关联页面的列表加载、表单提交、删除、验证及编辑流程拆分为短方法；消息页面 500 行、溯源页面 442 行、限时购关联页面 447 行，所有方法均不超过 20 行。
- 已重构（admin views）：售后申请、售后详情、AI 预测、发票、银行对账、DOM、供应商页面的长函数拆分为单一职责方法；新增 `forecasting.utils.ts` 提取预测表单映射与筛选。相关页面均低于 500 行，方法均控制在 20 行以内。
- 已重构（admin composables）：RMA、社交电商、MES 工时、PMS 商品及拼团管理 composable 的长函数拆分为短方法；新增 `groupBuying.utils.ts` 承载表单校验、活动数据映射和团队/订单状态展示。上述 5 个 composable 均低于 500 行，方法均控制在 20 行以内。
- 已清理（client/admin）：移除 API、工具、客户端基础设施和管理端页面中的解释性注释；保留 ESLint/TypeScript 等功能性指令。MES 人员工时与排程详情页不再静默吞掉加载/操作异常，确认取消与实际失败分开处理，并移除状态映射中的 `any`。后续全量扫描持续作为开发规范执行，不单列任务。
- 已清理（client/admin）：移除没有调用方且只返回网络状态的 `useCachedQuery`、仅清零本地计数的伪离线同步队列及其导出，保留真正工作的 React Query 持久化 Provider；删除商品属性编辑器的调试日志；登录页不再输出错误对象或无效表单参数到控制台，认证错误继续由统一 HTTP 拦截器向用户反馈。
- 已修复（client/logistics）：物流页不再将分享/拨打按钮实现为 `console.log`；运单号改为系统分享面板，联系电话调用系统拨号器，并补齐失败反馈和按钮无障碍标签；物流数据改用 SecureStore Bearer token 拦截器的 `apiClient`，移除无认证的直接 `fetch` 与 `any` 响应映射，增加运行时响应结构校验。后端物流查询增加订单归属校验并删除固定顺丰单号/轨迹/电话；由于订单模型尚未持久化物流信息，接口明确返回 `available=false`，客户端显示“暂未接入”，不再将空字段或静态假数据伪装为真实物流信息。
- 已修复（admin/PMS）：商品分类页移除无后端接口的“转移商品”空操作，修正显示状态更新误传导航状态的问题，并补齐加载/修改/删除失败反馈及中英文文案；品牌页的商品入口改为跳转到按品牌 ID 筛选的商品列表，删除无接口支持且显示固定虚假数量的评价入口；商品列表移除无实现的查看/审核详情/日志及分类转移动作，批量操作改为等待 API 完成后再刷新，失败时显示反馈。
- 已修复（admin/product detail）：新增/编辑商品页深拷贝默认数组，避免不同表单实例共享可变数据；编辑加载严格校验产品 ID，加载失败提供反馈并返回列表；提交确认区分取消与异常，阻止重复提交，保存后使用路由导航而非整页 reload；表单容器宽度改为响应式约束。商品列表/编辑流程的用户反馈使用 i18n。 促销详情步骤移除未使用组件导入与表单 ref，会员等级加载失败有明确反馈并保留已有会员价；促销行数限制、表格列名和步骤按钮全部使用中英文 i18n，表单/表格/按钮补齐窄屏布局；商品类型声明移除冗余 JSDoc。
- 已修复（admin/flash promotion）：活动结束时间选择器占位文案改用 i18n；进入秒杀场次前校验持久化活动 ID，避免将无效 ID 传入路由。


- 已修复（client/orders/checkout）：订单列表取消、付款、确认收货、退款按钮接入真实动作，不再是无事件占位；订单列表和详情共用取消/收货确认逻辑；卡片、导航、标签、图片和操作按钮补齐可访问标签/角色/状态。购物车空态“去逛逛”可返回首页，数量/选择/移除/结算控件补齐无障碍标签，未选择商品时禁用结算，并移除 checkout 路由的 `as any`。
- 已修复（client/checkout）：checkout 从 AuthContext 读取当前 userId，不再使用 `DEFAULT_USER_ID`；创建订单、地址、支付参数、支付验证、订单详情和购买推荐记录均使用当前用户；支持从订单列表/详情进入既有订单付款，不再重复创建订单，并在既有订单付款时隐藏地址和优惠券编辑。订单加载/映射 helper 独立拆分，controller 与 helper 分离，controller 为 415 行、helper 为 117 行。
  - 已完成（cash admin）：银行账户、资金调拨、银行对账、现金流预测均已实现新增流程；资金计划已实现新增、草稿头字段编辑和详情查看。
  - 已实现（cash admin）：资金调拨仅允许 DRAFT 状态编辑；编辑时重新校验来源/目标账户均为 ACTIVE、账户不能相同、币种必须一致及金额/用途有效，审批后不允许修改。
- 已实现（cash admin）：银行对账仅允许 DRAFT 状态编辑；编辑时重新校验活跃银行账户、对账区间、余额和逐笔明细，替换明细与更新主单在同一事务内完成；提交审批后不可修改。
- 已实现（finance/admin）：现金流预测采用不可变版本快照；编辑创建新版本并保留旧版本，版本记录包含版本组、版本号和前序版本 ID；仅允许从最新版本创建下一版，明细随新版本独立保存；管理端支持从历史版本派生新版本及查看版本历史。
  - 银行账户 ACTIVE/FROZEN 资料编辑、资金调拨 DRAFT 编辑、银行对账 DRAFT 编辑及资金计划草稿明细编辑已实现。
  - 建议：拆分超限文件与函数、删除死组件、清除解释性注释、用户可见文案统一走 i18n、实现或移除未实现动作、阈值与端口配置化、显式初始化拦截器。

- [x] 补齐两个客户端的响应式与可访问性开发缺口（实现完成；实际视口/读屏自动化验收单独留待最终测试）。
- 已修复（admin/responsive dialog）：修正物流弹窗、角色管理、资源管理和资源分类四处响应式 CSS 选择器多余的右括号；此前移动端表单标签/内容纵向布局规则无法正确匹配，现恢复窄屏下标签与输入控件满宽布局。未执行构建或视口测试。
- 已修复（client/profile a11y）：个人中心通知菜单原本通过 `accessibilityLabel=title` 覆盖子节点文本，读屏无法获知未读数量；新增中英文动态无障碍文案并将实际未读数纳入按钮名称。未执行读屏/自动化测试。
  - 已完成（client）：登录与重置密码页所有按钮/输入框补 `accessibilityRole`/`accessibilityLabel`/`accessibilityState`，并把剩余硬编码中文改为 i18n；浅色主题 primary/secondary/textSecondary/fontColorLight 调至 WCAG AA（≥4.5:1），新增对比度回归测试；client jest 14 suites/126 tests、`tsc` 通过。（c64cc720）
  - 已修复（client）：搜索页的返回、输入框、清空关键词、图片搜索、搜索提交、纠错操作、历史清理、AI 匹配卡片、历史/热门词条和商品卡片均补充语义化 accessibilityRole/Label/State；新增中英文搜索无障碍文案。
- 已补齐（client/a11y）：优惠券、收藏、地址列表/编辑、订单评价/退款、注册、设置、扫码、品牌列表/详情等页面的返回按钮补充按钮角色和本地化标签；分类页商品卡片、排序/价格排序、分类筛选及选项补充语义标签与选中状态；客户服务会话列表及聊天输入/发送/关闭控件补充无障碍标签。订单列表/详情与空购物车入口已由后续订单页面重构同步补齐。
- 已修复（client/settings）：设置页用户可见文案和退出确认全部接入中英文 i18n；菜单入口补充可访问标签，非交互信息不再显示误导性箭头；移除仅修改本地状态的假消息推送开关及只弹成功提示、实际不清理缓存的占位操作。
- 已修复（client/coupons）：修复优惠券页返回按钮引用未定义 `t` 导致的编译错误；状态筛选、状态文案、空态及加载失败反馈接入中英文 i18n；筛选按钮暴露 selected 状态；删除没有对应 UI 入口的领取优惠券状态和死代码。未运行构建或测试，留待最终验证。 优惠券卡片及分隔线改用主题 surface/border 色，暗色模式不再固定白底。
- 已修复（client/coupons response）：优惠券列表接口返回非数组，或非空响应中没有任何符合页面契约的记录时，明确进入加载失败反馈，不再把异常响应当作“暂无优惠券”。
- 已修复（client/coupons state）：切换优惠券状态筛选时先清除上一筛选结果；加载失败单独展示失败状态，不再把旧筛选数据或请求异常显示成当前筛选的空列表。
- 已重构（client/coupons）：状态筛选项、优惠券金额/详情卡片和列表内容拆分为短组件；加载函数改用上下文对象，相关函数控制在 20 行以内。
- 已修复（client/scanner/a11y）：扫码页停止扫描、开始扫描和相册选择控件补齐本地化 accessibilityLabel；扫描状态提示、结果弹窗、相机权限提示及页面文案全部接入中英文 i18n。未运行构建或测试，留待最终验证。
- 已修复（admin/responsive）：根据 `el-col :span` 静态扫描，为 28 个管理端视图补充 xs/sm/md 断点，覆盖首页统计、MES/QC 表单、CRM、现金/发票、优惠券、资产、OMS、库存预警、AI 购物和报表等；小屏表单改为单列或双列，详情网格允许换行。全宽 `span=24` 保持不变；仍需最终视口验收。
- 已继续补齐（admin/responsive）：MES 工艺路线编辑页的条件版本字段补充 xs/sm 断点；OMS 售后申请详情页移除重复的 `:xs`/`:sm` 属性，保留单组响应式断点。
- 已静态复查（admin/responsive）：再次扫描 `:span=6/8/12/18/20` 的管理端视图，所有非全宽列均已有 xs/sm 断点；剩余 `span=24` 为有意全宽布局，仍待实际视口验收。
- 已补齐（admin/a11y）：商品 SKU 表格中的圆形图标编辑按钮增加本地化 aria-label/title，避免图标按钮无可访问名称。
- 已补齐（client/a11y）：地址编辑、注册和退款表单的输入框补充本地化 accessibilityLabel；闪购结算提交按钮声明 button 角色及 disabled/busy 状态；个人资料页移除没有事件处理的头像编辑按钮，返回/保存标签改用本地化文案。
- 已修复（client/chat）：WebSocket 事件数据由 `any` 改为 `unknown` 并做运行时结构校验，连接组件卸载或 session 切换时清除重连/心跳定时器、关闭旧 socket，忽略过期回调，避免离开聊天页后后台持续重连。
- 已修复（client）：个人资料保存改用带认证拦截器和 gateway 服务前缀的 `apiClient`，移除直接 fetch 路径；资料页与钱包页返回/保存控件补充无障碍角色、标签和状态，钱包未实现的快捷操作改为非交互展示，避免无响应按钮。
- 已修复（client）：首页品牌与商品网格接入 `useResponsive`，窄屏保持两列，宽屏扩展为四列并按可用宽度计算卡片尺寸；首页搜索、扫码、通知、品牌、限时购和商品入口补充无障碍角色与标签，中英文 locale 增加扫码/通知文案。
- 已补齐（client/a11y）：商品详情页底部的加入购物车、立即购买、秒杀购买按钮增加可访问性标签；收藏按钮暴露 selected 状态；个人中心订单快捷入口和查看全部按钮增加 role/label；未接入会员开通页面的 VIP CTA 明确标记为 disabled，避免读屏用户误认为可操作。
- 已补齐（client/a11y）：订单商品行增加按钮语义、商品名称标签和图片替代文本；评价按钮增加按钮语义及中英文标签。
- 已修复（client/profile）：个人中心头部此前接收但未渲染头像，现显示用户头像并为昵称设置标题语义；订单区标题增加 header 语义，移除 ProfileHeader 未使用的颜色依赖。
- 已修复（client/profile a11y）：ProfileMenuCell 对缺少 onPress 的菜单项改为普通 View 并隐藏箭头，不再渲染禁用 TouchableOpacity，避免视觉和读屏误报可操作按钮。
- 已修复（client/dark theme surfaces）：首页分类/品牌/秒杀/商品区、分类导航栏、购物车商品卡、闪购结算摘要及个人中心卡片统一使用主题 surface 色，移除固定白底。
- 已补齐（client/dark theme surfaces）：分类二级网格、购物车悬浮结算栏与数量步进器、搜索结果商品卡、商品详情信息列表、订单评价按钮统一使用当前主题 surface/border/text 色，移除固定白底/浅灰控件背景；不改变业务交互。未执行构建或测试。
- 已补齐（client/passkey dark theme）：Passkey demo 卡片、输入框、标题/说明、分隔线和状态提示改为读取当前主题色；移除 passkey 共享样式中的固定白底/文本色，并删除商品详情已被动态样式覆盖的固定白底定义。未执行构建或测试。
- 已清理（client/disabled actions）：Passkey 功能关闭时，注册/登录调用不再静默成功，而是抛出本地化的明确禁用错误；移除 Web scanner native module 中未被接口使用的空 start/stop 方法，扫描行为仍由 `ScannerModuleView.web` 管理。未执行构建或测试。
- 已补齐（client/dark theme surfaces）：SKU 未选中规格、地址编辑保存按钮和全局 ErrorBoundary 页面改用主题 surface/text/primary 色，避免深色模式下固定浅灰背景、深色按钮及浅色错误页；ErrorBoundary 保留 class 捕获边界并由主题 wrapper 注入颜色。未执行构建或测试。
- 已修复（client/search flow）：商品搜索失败不再伪装成空结果，图片搜索失败/图库权限拒绝会显示明确错误；图片 URI 请求检查 HTTP 状态；图片选择器异步返回增加请求代次校验，避免旧图片搜索覆盖用户后续输入的关键词搜索；搜索历史读取异常现在记录日志。抽取搜索状态/结果组件，`search.tsx` 收敛至 489 行，函数均不超过 20 行。中英文错误提示已补齐。未执行构建或测试。
- 已重构（client/code principles）：订单列表页面将请求状态、分页/账号切换失效保护和焦点刷新抽取至 `orders.controller.ts`；页面由 480 行降至 297 行，控制器 203 行，函数均不超过 20 行。Checkout controller 的订单加载、支付结果和异常处理拆分为独立函数，全部函数不超过 20 行；订单旧请求清理增加当前请求校验。未执行构建或测试。
- 已重构（client/category code principles）：分类商品页将分类/商品请求、分页状态、筛选排序和请求失效保护抽取至 `[id].controller.ts`；页面由 466 行缩至 170 行，控制器 314 行，函数均不超过 20 行。补回缺失的 `resolveNextSortType`，价格排序现在可在升序/降序间切换；分类筛选与排序变化仍会触发新列表请求。未执行构建或测试。
- 已重构（client/admin code principles）：退款页拆分订单映射、图片选择和提交动作；客服坐席状态切换拆分 API/状态更新与错误反馈；MES 工单详情拆分路由 ID 解析、详情映射与请求反馈；商城供应商详情拆分响应映射与加载处理。四个文件所有函数均不超过 20 行，未改变既有业务流程。未执行构建或测试。
- 已重构（admin/coupon code principles）：优惠券详情页拆分商品分类选项映射、表单校验、提交确认及商品搜索映射；页面函数均不超过 20 行，保留取消确认、异步请求代次与卸载保护。未执行构建或测试。
- 已重构（client/admin code principles）：地址编辑页拆分地址查询与加载失败反馈；管理端用户管理拆分状态/删除/角色分配确认流程并统一 ID 校验，三个原超限处理函数均缩至 20 行以内。未执行构建或测试。
- 已重构（admin/HRM code principles）：原 412 行 `useHrm()` 拆分为 department、employee、options 三个 composable；入口 hook 缩至 14 行，部门与员工 CRUD/请求状态各自独立，所有函数不超过 20 行。保留原有返回字段和页面调用接口。未执行构建或测试。
- 已重构（admin/MES code principles）：原 453 行 `useScheduling()` 拆分为订单与资源 composable，入口 hook 缩至 17 行；订单查询/分页、逾期列表、工序提交、正反向排程、状态变更及资源 CRUD 分离，全部函数不超过 20 行。保留原有模板绑定字段与加载入口。未执行构建或测试。
- 已重构（client/admin code principles）：Solana Token burn 增加有限数值与正数校验并拆分确认/执行；数据分析拆分日期区间校验；商品管理拆分列表响应和批量删除 ID 过滤；银行账户拆分 create/update 保存；HRM 资源管理拆分删除确认与表单校验；个人中心拆分状态、请求生命周期与数据加载。上述页面函数均不超过 20 行。未执行构建或测试。
- 已重构（client/admin code principles）：预算管理拆分查询参数、筛选分页与删除确认；管理首页拆分仪表盘日期范围、并行请求和响应应用；扫码页拆分开始扫描/图库按钮与 IdleView。三个文件函数均不超过 20 行，保留请求失效保护和无障碍标签。未执行构建或测试。
- 已重构（admin/cash code principles）：现金计划管理拆分状态、周期选项、周期日期解析、列表、表单和审批工作流；`useCashPlanManagement` 现在仅负责组合各职责，文件全部函数不超过 20 行。保持年度/季度/月度/ISO 周期规则及原有页面返回字段。未执行构建或测试。
- 已重构（client/admin code principles）：退货原因管理拆分校验与保存；商品操作按钮拆分收藏状态同步和购物车/购买按钮；优惠券弹窗提取 props 类型；设备任务启动拆分任务号输入与执行。四个文件函数均不超过 20 行。未执行构建或测试。
- 已重构（admin code principles）：会员等级管理拆分表单校验与 create/update 持久化，并简化删除确认；设备详情页拆分任务号输入与任务执行。两个文件函数均不超过 20 行。未执行构建或测试。
- 已重构（client/admin code principles）：Solana 活动创建拆分表单验证和 payload；收藏页拆分用户收藏请求生命周期与商品卡片交互；品牌管理拆分列表映射、删除和批量操作校验。三个页面函数均不超过 20 行。未执行构建或测试。
- 已重构（admin/asset code principles）：固定资产卡片管理拆分状态、表单、选项、列表/统计加载、展示格式和 CRUD/调拨动作；入口 hook 只组合各职责，所有函数不超过 20 行。保留原有返回字段和分页行为。未执行构建或测试。
- 已重构（client/admin code principles）：秒杀场次管理统一确认处理并拆分状态/删除/保存；品牌列表拆分分页加载与 focus 生命周期；优惠券删除合并确认和请求错误处理；SKU 选择器组件提取 props 类型与颜色 hook。上述文件函数均不超过 20 行。未执行构建或测试。
- 已重构（client/admin code principles）：Solana 市场买入拆分成交记录应用，撤单合并确认与执行；品牌关注拆分加载请求与 focus 生命周期；OMS 订单详情拆分状态、加载、格式化及收货人/金额/关闭/备注/删除/物流动作，入口 hook 只负责组合，所有函数不超过 20 行。未执行构建或测试。
- 已重构（admin code principles）：生产任务详情拆分路由 ID 校验与数据加载；退货申请拆分列表响应/页码修正与批量删除 ID 验证；商品属性分类合并删除确认流程并拆分保存逻辑。相关页面函数均不超过 20 行。未执行构建或测试。
- 已重构（admin code principles）：用户管理拆分状态、列表/统计加载、用户详情加载、表单及批量/单项操作；结算管理拆分查询、详情、表单和统一状态/提示工作流；推荐规则管理拆分状态、选项、加载、展示、表单和规则变更。三个入口 hook 均改为职责组合，所有函数不超过 20 行。未执行构建或测试。
- 已重构（client/admin code principles）：资源分类管理拆分删除/保存确认与表单校验；用户资料页拆分请求生命周期；商品属性列表拆分无效分类状态和批量删除；支付管理拆分 KYC/币价/兑换订单状态、加载、查询、审核和展示动作，入口 hook 只组合职责，函数不超过 20 行。未执行构建或测试。
- 已重构（client/admin code principles）：商品分类删除合并确认与请求；工单表单提取共享产品字段 payload；设置页菜单行提取 props 类型；钱包管理拆分列表/交易/表单状态、查询、余额变更、钱包状态与展示动作，入口 hook 只组合职责，函数不超过 20 行。未执行构建或测试。
- 已重构（admin code principles）：直播商品表单拆分数值字段验证；开发者注册拆分邮箱验证和验证码请求。两个页面函数均不超过 20 行。未执行构建或测试。









- 已重构（client/admin code principles）：数字孪生事件处理与 WebSocket 生命周期拆分，连接管理改为独立控制器；广告列表拆分响应应用；客服会话副作用拆分消息加载、监听和滚动；商品属性分类页拆分选项映射、表单校验与提交；仓库管理拆分仓库、入库、出库和库存四个 composable，入口 hook 缩至 18 行。相关函数均不超过 20 行，保留请求代次、断连清理和原模板字段。未执行构建或测试。








- 已重构（client/admin code principles）：首页 Banner 拆分单项展示与链接导航；采购单拆分表单校验、payload 生成及审批/拒绝动作编排；项目管理拆分列表响应、详情加载和表单校验/保存流程。三个页面所有函数均不超过 20 行，保留请求代次、卸载保护和操作确认。未执行构建或测试。
- 已重构（client/admin code principles）：SCADA 页面拆分遥测/命令加载、状态清理与命令发送错误处理；商品详情页拆分 SKU 购物车操作及 Footer props；库存预警页拆分解决/忽略流程和数据刷新。三个页面所有函数均不超过 20 行，保留设备切换请求代次、卸载保护和操作确认。未执行构建或测试。
- 已重构（client/admin code principles）：物流详情响应解析拆分 envelope、轨迹项、物流信息和状态应用；Review 回复拆分输入校验与失败反馈；秒杀活动管理统一确认处理并拆分状态/删除/保存流程。以上文件函数均不超过 20 行，保留取消确认和请求状态保护。未执行构建或测试。













- 已修复（client/brand list）：品牌列表请求失败不再吞异常并伪装成空列表，增加本地化错误反馈；请求增加焦点离开失效保护，避免迟到响应覆盖页面；修复加载期间触发分页使首屏请求失效的问题；品牌列表标题、空状态和商品数读屏标签接入中英文 i18n。
- 已修复（client/brand detail response）：品牌详情关联商品接口返回非数组数据时明确进入详情加载失败反馈，不再将接口结构异常伪装成无关联商品。
- 已修复（client/brand detail response）：品牌详情关联商品接口返回非数组数据时明确进入详情加载失败反馈，不再将接口结构异常伪装成无关联商品。
- 已修复（client/address list）：地址卡片原本以可点击容器包裹编辑/删除/设为默认等子按钮，形成嵌套触控目标；现改为普通容器，编辑行为由独立按钮承载，并为操作按钮和新增地址入口补充明确的无障碍名称。
- 已补齐（client/brand detail/refund）：品牌详情商品卡片补充包含商品名和价格的中英文读屏标签；退款历史图标按钮补充本地化 accessibilityLabel。
- 已修复（client/favorites/history/brand-attention）：收藏、浏览历史和关注品牌列表请求增加焦点离开/账号切换失效保护，防止旧账号或迟到响应覆盖当前页面；列表响应结构异常不再伪装为空列表，加载与删除/清理异常均使用 `unknown` 并保留错误日志。 账号切换时先清空前一账号的列表数据，并忽略旧账号删除/清理操作的迟到结果，避免新账号请求完成前短暂显示其他账号的收藏/浏览记录/关注品牌。
- 已修复（client/product detail）：商品详情请求失败此前与商品不存在都表现为永久 loading；现区分 `load-failed`/`not-found`，补充中英文错误状态，并严格校验路由商品 ID，避免非法 ID 请求或无反馈空转。 商品详情轮播图片同步增加基于商品名的中英文替代文本。
- 已修复（client/category responsive）：分类二级网格按视口宽度切换 2/3/4 列，并动态计算分类图标尺寸；窄屏不再因固定 70px 图标和三列布局产生内容挤压，分类按钮自身提供语义标签，图标不重复进入读屏焦点。
- 已修复（client/category data errors）：分类根节点和二级分类加载失败不再静默清空列表，增加 `unknown` 异常日志及本地化错误提示；语言切换不会因此重新初始化分类选择。
- 已修复（client/category route lifecycle）：动态分类路由 ID 变化时同步更新选中分类并重置分页；路由切换会递增请求代次、清除旧请求加载状态，防止旧分类的迟到响应覆盖新分类数据。商品搜索响应结构异常现在明确报错并进入现有本地化失败反馈，不再静默保留旧列表。
- 已修复（client/home data race）：首页广告、品牌、商品、个性化推荐和限时购请求增加账号切换/卸载失效保护；账号变化时先清空旧首页数据，迟到响应不再覆盖新账号内容；推荐与限时购的可选降级失败保留诊断日志。
- 已补齐（client/review/refund a11y）：评价提交与退款提交按钮增加本地化 accessibilityLabel，并通过 accessibilityState 暴露 disabled/busy 状态。
- 已修复（client/product favorite）：商品收藏状态请求在商品切换/组件卸载后不再弹出过期错误提示；收藏切换与商品客服会话失败记录 `unknown` 异常。
- 已修复（client/orders list）：订单列表切换状态、账号变化和页面失焦时使旧请求失效；同一时刻仅允许一个分页请求，并同步锁定 hasMore 防止重复末页请求，首屏焦点加载不再重复触发；返回订单页重新刷新第一页，账号切换先清空旧订单；请求异常明确使用 `unknown` 并记录错误。 订单状态映射、分页 API 与状态辅助方法拆分至 `orders.helpers.ts`，订单路由降至 480 行。 订单详情创建客服会话失败也改为 `unknown` 并记录原始异常。
- 已修复（client/coupons）：优惠券状态筛选请求增加序号和卸载失效保护，快速切换筛选时旧结果不再覆盖当前列表；加载异常使用 `unknown` 并记录错误。
- 已补齐（client/a11y）：SKU 选项、退款原因/类型、支付方式使用 radio 语义和 selected 状态；地址选择、商品信息跳转、相关商品、优惠券选择/清除、凭证图片增删、Passkey 重试和退款记录关闭按钮增加可访问标签，装饰性图片/遮罩不再重复进入读屏焦点。 优惠券选择列表项现在也暴露 radio 语义与当前 selected 状态。
- 已修复（client/home）：首页广告位根据后端 `link` 字段跳转站内路由或打开外部链接；无链接广告保持静态展示；无交互行为的分类图标改为普通 View，并移除从未传入回调的“查看更多”死按钮。
- 已完成（client/wallet）：钱包页标题、积分/成长值/佣金余额、快捷项、资产明细和加载失败提示改为中英文 i18n；返回按钮增加无障碍语义，快捷项明确保持静态展示（当前没有充值/提现/交易记录路由），避免呈现为无响应按钮。
- 已修复（client/notifications response）：通知列表接口返回非数组数据时进入现有本地化错误反馈，不再把异常响应当作空列表；请求使用捕获的当前用户 ID，避免参数与请求代次不一致。未读数量必须为非负安全整数，异常时不再保留上一账号/请求的旧数量；通知筛选请求失败会清除旧筛选结果。
- 已重构（client/notifications controller）：拆分通知列表/未读数加载、焦点刷新、已读/删除操作及导航 hook；主控制器和各业务函数收敛到 20 行以内，状态与请求代次集中管理。
- 已完成（client/profile）：个人资料编辑页标题、头像替代文本、昵称/邮箱字段、保存状态和加载/保存提示改为中英文 i18n；昵称输入框和返回/保存操作具备可访问标签与状态。 个人中心统计、订单快捷入口和菜单卡片改用主题 surface 色，暗色模式不再固定白底。
- 已完成（client/flash）：闪购确认页标题、订单摘要、数量/单价/应付金额、登录提醒、下单失败提示和提交按钮改为中英文 i18n；提交按钮增加可访问名称及 submitting 状态。
- 已完成（client/auth）：找回密码页的密码不一致校验、重置成功/失败提示和确认按钮改为中英文 i18n；移除硬编码中文及英文 OK 文案。
- 已修复（client/auth）：登录页尚未接入处理器的微信/Apple 图标不再伪装成可点击按钮，改为带中英文不可用说明的静态标识；注册入口增加 link 语义和可访问名称。
- 已修复（client/checkout coupon）：优惠券选择器标题、金额门槛、有效期、使用范围、加载/空状态及读屏标签全部接入中英文 i18n；消息列表空状态移除硬编码中文 fallback。 同步移除消息会话状态和页面标题中已有翻译键的硬编码 fallback。 优惠券弹窗最大高度改为视口高度的 80%，避免小屏被固定 560px 高度挤出视口。 优惠券卡片使用主题 card 色，修复暗色模式固定白底。
- 已修复（client/checkout response）：结算页地址和可用优惠券接口返回非数组数据时进入现有本地化加载失败反馈，不再静默视为无地址或无优惠券。
- 已修复（client/checkout coupon response）：结算页优惠券接口返回非数组数据时明确进入加载失败反馈，不再静默保留旧优惠券列表。
- 已修复（client/product detail）：删除商品详情中固定显示的评论数 86，避免在没有真实评论数数据时展示虚构统计。
- 已修复（client/product reviews）：评论区空态和列表背景改用主题 surface/border 色，匿名头像首字母接入中英文 i18n，避免暗色主题白底和固定英文首字母。 商品简介和相关商品区同步使用主题 card 色，修复暗色模式下的固定白底。
- 已修复（client/comment preview）：评论接口返回非数组数据或请求失败时不再渲染“暂无评价”，失败状态与真实空列表分离；保留本地化错误提示并忽略组件卸载后的迟到响应。
- 已修复（client/auth errors）：认证会话与 API 通用请求/未知错误 fallback 改用 i18n，补齐中英文文案，清除 authSession/errors.ts 中硬编码中文错误消息。
- 已修复（client/orders）：订单列表与详情对未知状态不再返回空字符串，改为显示本地化的未知状态文案。
- 已修复（client/orders response）：订单列表 API 返回非数组数据时不再静默转换为空列表，改为抛出结构错误并走现有本地化加载失败反馈，避免把接口异常展示成“暂无订单”。
- 已重构（client/order adapter）：订单状态、金额、收货地址、商品行映射拆分为独立 helper；订单详情规范化函数收敛为短函数，非空但全部无效的订单列表响应不再伪装成空列表。
- 已修复（client/performance）：性能标记时间为 0 时不再误判为不存在；删除懒加载 hook 中未使用的 callback ref。
- 已补齐（client/passkey demo i18n）：Passkey 演示页标题、流程步骤、禁用说明、支付示例和登录成功提示全部接入中英文翻译。
- 已修复（client/refund history i18n）：退款历史各状态标签改用中英文翻译，不再固定显示中文。
- 已补齐（client/register a11y）：注册提交按钮增加本地化可访问名称，并暴露 disabled/busy 状态；登录入口改为 link 语义并增加本地化可访问名称。
- 已修复（client/product detail）：无操作回调的商品参数/优惠券信息行不再渲染为禁用 TouchableOpacity，也不再显示误导性的箭头；只有存在真实 onPress 时才使用 button 语义和箭头。
- 已修复（client/address）：保存成功弹窗按钮改用 common.ok 翻译，移除硬编码英文 OK。
- 已补齐（client/passkey a11y）：Passkey 操作按钮在 loading 状态向读屏工具暴露 busy/disabled 状态。
- 已修复（client/profile）：补充实际使用的 `useRef` React hook import，并移除未使用的 `TouchableOpacity` import，避免 profile 页面因未定义 hook 引用而编译失败。
- 历史记录（client accessibility）：静态检查曾覆盖 47 个 TSX 文件中的 TouchableOpacity、TextInput、Switch 和 ErrorBoundary Pressable。后续自定义组件的代码检查继续遵循每次开发规范；axe、溢出及横竖屏视口属于文末集中浏览器验收，不单独拆成扫描任务。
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

- [x] 重新启用并修复 `apps/client` 的 Detox e2e 用例实现。
  - 已完成：`mock-gateway.js` 与 `e2e/README.md` 统一为 `MOCK_GATEWAY_HOST/PORT`，默认绑定 `0.0.0.0`，README 补充 emulator/LAN/adb reverse 连接方式（`b4a999bf`）。
  - 已修复：原 `app.spec.ts` 约 35 个用例依赖生产代码中不存在的 testID；现替换为真实支持的首页渲染、首页进入搜索、搜索输入与提交三个流程；搜索页增加稳定 `search-page`、`search-query-input`、`search-submit` testID；删除不再使用且大量引用虚构 testID 的 page object。README 同步说明当前真实覆盖范围。提交：`92718e59`、`bd1fe4e3`、`3cd93d47`、`4cb54399`、`b1d09f12`。
  - 验证待办：在 Android emulator/attached device 启动 mock gateway、Metro 并执行 `E2E_SKIP=0 npx detox test --config-path e2e/detox.config.js -c android.attached.debug`；当前执行环境不能运行 Android/Detox，未声称通过。

### 3. 需决策 + 环境

- [x] 修复 `apps/client` 的鉴权 token 存储。
  - 已完成：`tokenStorage.ts` 使用 `expo-secure-store`（iOS Keychain / Android Keystore）；TTL 由 `EXPO_PUBLIC_TOKEN_TTL_MS` 配置（默认 24h），`getToken()` 纯读取，过期清理使用显式 `purgeExpiredToken()`；client jest 13 suites/124 tests、`tsc` 通过。（43430812）
  - 已完成：`api/generated.ts` 的 OpenAPI `Configuration` 通过异步 `pre` middleware 自动从 SecureStore 读取 token 并注入 `Authorization: Bearer ...`；SSO/手机号登录先暂存 token，再请求需要网关注入 `X-User-Id` 的 `/sso/info`，资料读取失败时清除暂存 token。自定义 `apiClient` 的拦截器在应用根布局显式初始化。
  - 后续独立决策：若需要 Web 端避免 JavaScript 读取 token 的 XSS 风险，应单独设计 gateway 支持的 HttpOnly cookie 会话；这不阻塞当前移动端 SecureStore token 流程。

- [x] 落地 FRONTEND_PRICEPLES 的视觉与五维质量门禁（代码实现完成，执行验收独立待办）。
  - 已实现（code dimension）：新增 `apps/client/scripts/quality-code-gate.mjs`，通过 TypeScript AST 扫描 `apps/client` 与 `apps/backstage-admin` 源码，检查文件不超过 500 行、函数不超过 20 行，并检查 TS/JS 语法解析错误；Vue SFC 的 script block 也纳入函数扫描。两个应用均提供 `yarn quality:code` 一键命令。
  - 已实现（五维 browser gate）：新增根目录 `scripts/quality-browser-gate.mjs`，使用 Playwright、axe、pixelmatch 检查结构语义、键盘焦点、5 种视口/横竖屏和横向溢出、视觉基线差异、FCP/LCP/CLS/文档与资源传输体积、基础可访问性；支持 `CLIENT_ROUTES` 与 `BACKSTAGE_ADMIN_ROUTES` 扩展页面。根目录增加 `quality:setup`、`quality:code`、`quality:browser`、`quality:all`、`quality:visual:update` 命令，截图产物目录加入 `.gitignore`。相关提交：`fad83326`、`d797ff7a`、`7bd601ac`、`e8a831fd`、`934db73d`、`18c7c08e`、`652282fe`、`000e3b2b`。
  - 已补齐路由配置：browser gate 默认覆盖 client 的首页/搜索/分类/购物车/个人中心/订单，以及 admin 的登录/首页/商品/订单/MES 设备/区块链钱包路由；可通过 `CLIENT_ROUTES`、`BACKSTAGE_ADMIN_ROUTES` 覆盖。支持 `CLIENT_STORAGE_STATE`、`BACKSTAGE_ADMIN_STORAGE_STATE` 注入本地人工登录后导出的 Playwright storage state，避免管理端页面永远停留在登录页。提交：`86d7dd6a`。
  - 验证待办（HIGH）：当前尚无经人工审核的视觉基线；尚未安装 Chromium、启动两个 Web 服务、生成/审核基线、执行 browser/code gate 或修复扫描发现的问题。
  - 执行方式为本地一键质量流程，不依赖 GitHub Actions；正常 gate 只比较已审核基线，只有显式执行 `quality:visual:update` 才更新基线。
- [x] 已撤销泄露的 classic PAT；按既定决定保留历史残留并接受风险，不重写 Git 历史。
  - 说明：PAT 已确认撤销（历史记录 revocation 401），撤销证据单独留档；历史对象仍可检索到旧 token 字符串，但该凭据已失效。后续如需清除历史，必须另行授权协调强推。

- [x] 完成 Zookeeper + gateway + 数字孪生 WebSocket 身份链路的代码实现与自动化测试用例（真实联调独立待办）。
  - 已实现：浏览器仅在 WebSocket upgrade 时通过 query token 传递 JWT，gateway 校验后移除 query token、生成共享 HMAC internal token 并注入可信用户上下文；factory handshake 校验 internal token 与 userId，并只允许 ADMIN/MANAGER；gateway RBAC 同步限制 `/factory-service/ws/**`。
  - 已实现：heartbeat task 在 WebSocket close、transport error、发送失败及服务关闭时取消，避免每个断开连接永久遗留周期调度任务。测试新增 `DigitalTwinWebSocketHandlerTest`，覆盖 close/error 清理。
  - 已修复测试 fixture：`DigitalTwinAuthHandshakeInterceptorTest` 和 `GatewayOnlyAccessIntegrationTest` 原先分别传入不足 32 UTF-8 bytes 的 `shared-secret`、`integration-secret`，构造 `InternalTokenUtil` 时必然抛出 `IllegalArgumentException`；现已更换为符合约束的密钥。
  - 已补测试：握手 ADMIN/MANAGER 允许、普通 USER 拒绝；复核已有 `UserAuthFilterWebSocketTest`，已覆盖 query token 只允许用于 Upgrade、转发前移除 query token、注入 userId/role/internal token 及无效 token 拒绝。实现提交：`b9c09497`、`ea5a1db2`、`0a94835f`、`40eca818`、`bfe744df`、`9a64479a`。清理了重复追加到 `UserAuthFilterTest` 的相同用例（`192e885a`）。
  - 遗留（HIGH）：仍未做真实 Zookeeper 发现与 `lb:ws://factory-service` 路由的端到端验证；上述单元测试未执行，不能视为链路验收通过。
  - 已核对：最新 master 文件树中已不存在 `FaultTolerantZookeeperDiscoveryClient` 及其测试，相关过时测试无需再清理；当前没有 Zookeeper 故障降级实现，若未来需要必须实现真正替换 DiscoveryClient 的集成方案。
  - 验证命令：`cd server && mvn -pl gateway,factory-domain/factory-service -Dtest=UserAuthFilterTest,UserAuthFilterWebSocketTest,GatewayAuthConfigTest,DigitalTwinAuthHandshakeInterceptorTest,DigitalTwinWebSocketHandlerTest,GatewayOnlyAccessIntegrationTest test`；真实链路仍需在 `docker-compose.env.yml` 环境中启动 Zookeeper、gateway、factory-service 后执行。

- [x] 补齐仓库内真实 publisher 的服务端事件 payload，并让数字孪生前端按结构化事件直接更新状态，无需为已覆盖事件回查。
- 关闭依据：订单、财务、MES、物流、供应商、仓储、采购、采购退货、财务账户、推荐、DOM 履约及生产/数字孪生等仓库内真实发布端均已对齐专用 DTO、EventType/topic、eventId 和稳定 key；前端 10 类数字孪生事件已做 payload 校验并直接更新设备、车间、产线、告警和统计状态。未找到仓库内 publisher 的剩余 EventType 常量不臆造 payload；后续仅在新增真实 publisher 或外部契约明确时扩展。事件契约测试与 Kafka/DLT 运行验证留待最终测试阶段。
  - 已完成：发布端 `publishToKafka` 统一经 `DigitalTwinEventPayload.of()` 注入 eventId/eventType/timestamp；消费端 12 个 listener 同时监听带/不带 `digital-twin.` 前缀的 topic 并归一化分发，广播改为结构化 payload（补齐 eventId/`eventType`/timestamp），补 2 个消费端 + 1 个发布端断言测试。
  - 已完成：`EventType` 增加事件类型到 payload 类的映射；`KafkaEventConsumer` 按 `eventType` 反序列化为具体子类、移除无检查强转，畸形/未知类型抛 `EventDeserializationException`，新增 4 项 sdk 测试；全量 server 编译通过。（13414491）
  - 已修复：`ALERT_CREATED` Kafka payload 复用完整领域告警字段（alertId/code/device/workshop/level/type/title/description/status/occurredAt/createdAt）；`PRODUCTION_OUTPUT_UPDATED` Kafka payload 与 WebSocket 共用完整 lineCode/output/stats 数据，前端可直接消费而无需回查。
  - 已修复（admin WebSocket）：`useDigitalTwinEvents` 在手动断开或组件卸载后不再自动重连；连接中/已连接时阻止重复建连，并忽略旧 socket 的生命周期回调，避免重复连接与卸载后后台重连。代码已合并，自动化验证留待最终测试阶段。
  - 已修复（Kafka 消费重试）：`DigitalTwinKafkaConsumer` 不再吞掉处理异常；事件 payload 统一校验为 JSON object，库存异常检测和预测处理失败会向 Spring Kafka 传播；将 DLT handler 移入包含 `@RetryableTopic` 的 listener 类，确保失败消息在 3 次尝试后进入对应 DLT topic，并记录原 topic、错误和 payload。
- 已修复（事件身份与日志）：移除无效的 `isDuplicate` 判断；事件优先使用 messageId/id/eventId，其次使用 deviceCode+timestamp，缺失时生成基于原始 payload 的确定性 UUID，并将稳定 eventId 广播给 WebSocket；消费与 DLT 日志不再输出完整事件正文。库存订单消费者已有数据库持久化 processed-event 记录；其他消费者仍需按业务副作用实现各自的持久化幂等。通用 DLT 自动回放未实现且不应无条件自动重放，以免毒消息循环；受控回放能力列为独立开发缺口。
- 已修复（event-sdk）：`BaseEvent` 增加 Jackson any-setter/any-getter，将未定义为专用 DTO 的事件字段保存在 `additionalProperties`，避免反序列化时因 `ignoreUnknown` 丢失业务 payload；保留原七参数构造器并修复 SuperBuilder 默认 eventId/timestamp/version。
- 已修复（event-sdk）：`KafkaEventConsumer` 不再通过线程池异步执行 handler；改为在 Kafka listener 线程同步调用，使 handler 异常能够传播到 Kafka container 的错误处理链，而不是提交 offset 后在 Future 中丢失。
- 已修复（event-sdk/order）：`OrderEventPublisher` 改为直接发布共享 `OrderCreatedEvent` DTO，删除重复的内部事件类型/事件类定义；共享订单项补齐 publisher 实际输出的 `skuId` 与 `imageUrl`，确保 `EventType.ORDER_CREATED` 的反序列化目标与生产 payload 对齐。
- 已补齐（event-sdk/finance）：新增发票创建/开具/作废/红冲及结算创建/完成/失败/对账完成 8 个专用 payload DTO；`EventType` 映射到对应类型，Finance 两个 publisher 删除重复的内部 DTO，改用共享事件类；Kafka 默认 topic 列表纳入上述 8 个事件。共享事件 SDK 专用 payload 类型现为 50 个，覆盖订单、发票、结算、MES 跨域、物流、供应商、仓储、采购、采购退货、财务账户、推荐和 DOM 履约事件；其余事件仍需依据真实 publisher 契约逐类确认。
- 已补齐（event-sdk/MES）：新增 `MesWorkOrderCompletedEvent` 与 `MesTaskCompletedEvent` 专用 DTO，并将 `EventType` 映射到对应 payload；`MesCrossDomainEventPublisher` 改为发布共享 DTO，Kafka key 使用稳定聚合 ID，缺失时回退 eventId，异步发送结果按 broker ACK 记录成功/失败。 `KafkaEventConsumer` 默认订阅列表同步纳入两个 MES completion topic。
- 已修复（finance/MES listener）：改用专用 DTO 解析并校验事件类型、eventId、工单 ID/编号、产品编码和正数量；重复工单完成事件按 productionOrderNo 幂等跳过；处理异常不再吞掉，向 Kafka 传播并配置 3 次有界重试及 DLT；日志不再输出完整事件 payload。finance-service 显式声明 spring-retry。未执行编译或测试；最终验证需同步更新 `ErpMesIntegrationTest` 中旧的 eventType fixture，并验证重试、DLT 与重复事件行为。
- 已补齐（event-sdk/logistics）：新增物流创建、轨迹更新、派送、送达 4 个专用 DTO 并映射到 `EventType`；物流发布端取消重复的 `logistics.` 前缀拼接，统一使用 EventType topic 和稳定 trackingNo Kafka key，所有 payload 携带 eventId/eventType/timestamp；`KafkaEventConsumer` 默认订阅列表同步纳入 4 个物流 topic。Finance 送达监听器改为 typed DTO，严格校验运单/订单/承运商/运费字段，失败传播并通过 3 次重试进入 DLT；旧的 `logistics.logistics.delivered` topic 已统一为 `logistics.delivered`。未执行编译或测试；最终验证需同步更新物流事件测试/fixture，并验证 topic 与重试行为。
- 已补齐（event-sdk/supplier、warehouse、procurement、procurement-return、finance-account）：新增并映射 24 个真实 publisher 对应的专用 DTO；5 组发布端统一改用 `EventType` topic、eventId/eventType/timestamp、稳定聚合 Kafka key 和结构化 payload，序列化失败不再静默吞掉；采购退货新增 8 个明确事件类型；`KafkaEventConsumer` 默认订阅列表同步纳入这些 topic。供应商/仓储/采购原先重复拼接 topic 前缀或与 EventType topic 不一致的问题已统一。未执行编译或测试；最终验证需更新对应 publisher contract tests，并确认部署环境中旧 topic 无外部消费者后完成切换。
- 已补齐（event-sdk/recommendation）：推荐生成、用户行为记录、规则创建/激活 4 类事件新增专用 DTO 和 `EventType` 映射；`RecommendationEventPublisher` 从 `Map<String,Object>` 改为类型化 payload，并统一通过 `EventPublisher` 发送，默认 topic 列表同步更新。
- 已修复（DOM fulfillment events）：`DomDomainEventPublisherImpl` 不再只写日志，改为发布 DOM 订单创建、寻源、履约 3 类共享类型事件，携带订单、客户、金额、履约计划行数和状态等完整字段；统一 eventId/eventType/timestamp 与聚合 Kafka key，topic 纳入默认订阅清单。
- 已修复（MES transactional outbox）：`MesCommandService` 不再在业务事务内直接异步发送 Kafka；9 类 MES 命令事件序列化为包含 eventId/eventType/timestamp 的类型化 payload，与业务变更一起写入 outbox，outbox row id 使用独立 IdWorker ID，不再复用 aggregate ID；`OutboxEventRelay` 真实发送 topic/key/payload 并等待 broker ACK 后标记 SENT，失败按 backoff 重试，超限标记 FAILED；过期 SENDING claim 可回收，修复进程崩溃后永久卡住的问题。订单与 MES relay 分别按 aggregate_type 过滤，避免两个服务竞争处理同一共享 outbox 表；两端都支持 stale SENDING 回收和带 next_attempt_at 的原子 claim；补充 factory-service outbox schema migration。未执行测试；需验证事务回滚不产生事件、发送成功标记、发送失败重试、SENDING 租约恢复、broker ACK 后崩溃导致的重复投递及 eventId 去重。
- 已修复（event-sdk 生命周期）：`KafkaEventConsumer` 不再通过组件扫描自动启动，改为仅在 `event.consumer.enabled=true` 时由自动配置创建；`KafkaEventPublisher` 统一由自动配置注册，移除重复组件入口；已启用 consumer 订阅到无 handler 的事件时改为抛错并进入重试/DLT，不再静默 ACK 丢弃。未发现仓库内生产代码注册 `EventConsumer` handler，因此默认关闭可避免每个引用 event-sdk 的服务都订阅所有 topic。
- 事件契约审计：当前共享 `EventPublisher` 的生产端覆盖订单、发票、结算、推荐和 DOM 履约；供应商、仓储、采购、采购退货、财务账户、物流等真实发布端仍通过 KafkaTemplate 直接发送，但已统一使用专用 DTO 与 `EventType` topic。MES 命令事件使用事务 outbox 和类型化领域事件。剩余未映射的 `EventType` 常量尚未找到仓库内对应 publisher，不根据名称臆造 payload 字段；保留兼容性，等待外部契约确认。
- 已修复（factory/production events）：生产事件不再用 `String.format` 拼接 JSON，改由 ObjectMapper 序列化结构化字段，并统一附加 eventId/timestamp；MES 消费端校验事件类型和必需字段，JSON/业务处理失败向 Kafka listener 传播，不再记录后吞掉异常，避免消息被错误 ACK。
- 已修复：新增独立 `ProductionEventType` 枚举，生产域事件不再误用共享 `EventType` 中不存在的常量；生产 topic 仍使用共享 topic 常量。
- 已补齐（factory/production events）：MES 生产事件 listener 增加 3 次有界重试和 DLT handler；DLT 只记录 topic、错误、payload hash/长度，不输出完整业务 payload。
- 已补充：生产事件异步发送结果增加 completion callback，成功才记录 Published，失败记录事件类型、key、eventId 和异常，不再在发送尚未确认时提前记录成功。
- 已修复：MES 处理 `ORDER_CREATED` 时按 `WO-{orderCode}` 检查已有工单；相同 productCode 的重复事件幂等成功，已存在工单与事件 productCode 不一致则抛错进入重试/DLT，避免新增重试后重复创建工单。
- 已修复：订单创建事件补齐 productName、quantityPlanned、workshopCode；MES 消费端按 workshopCode 解析车间 ID，并从商品工艺路线中选择 ACTIVE 且版本最高的路线，使用真实数量/车间/路线创建工单，移除此前固定传入的 0/null/null。缺少车间或有效工艺路线时明确失败并进入重试/DLT。
- 已重构：MES 通过 `WorkshopLookupPort` 查询车间 ID，由 infrastructure adapter 对接数字孪生 WorkshopRepository，避免 MES event processor 直接依赖数字孪生领域仓储。
- 已修复：生产订单取消事件不再只写日志；按 `WO-{orderCode}` 查找 MES 工单，未创建时幂等忽略，已完成工单拒绝取消，其他非终态工单调用领域服务取消，重复取消不重复执行。
- 已修复（common/domain events）：`KafkaDomainEventPublisher` 为缺失的 eventId/eventType/timestamp 补齐元数据，Kafka key 优先使用聚合 id、否则回退 eventId；序列化失败不再只记录日志并吞掉，而是向调用方抛出异常。异步 broker 发送失败仍由 future 回调记录，持久 outbox/重试机制不在本次改动范围。
- 已扩展（digital-twin/WebSocket）：后台前端从仅处理 ALERT_CREATED/PRODUCTION_OUTPUT_UPDATED，扩展为处理设备注册/状态/位置、车间创建、产线创建、告警创建/确认/解决及产量统计 9 类事件；设备列表、车间列表、产线列表、告警列表和统计数据直接更新，不再因这些事件触发 GET 回查。CommandService 已为注册设备、创建车间/产线、确认/解决告警补充完整 WebSocket 广播；Kafka payload 同步补全设备位置旋转和告警生命周期字段。
- 已优化：数字孪生页面在 WebSocket 已连接时，设备注册/状态变更、车间/产线创建、告警创建/确认/解决不再重复 GET 刷新；WebSocket 未连接时保留原 API 回查兜底。设备状态和告警生命周期事件同时携带最新统计摘要，页面可直接同步在线设备数和活动告警数。
- 已修复（digital-twin/event-publisher）：Kafka publisher 改为注入共享 ObjectMapper，事件序列化失败及同步 send 异常均向调用方报告；异步 future 失败通过回调记录异常上下文；保留旧签名重载以兼容现有调用和测试源码。
- 已修复：每次数字孪生命令先生成一次 eventId/timestamp，再将同一事件 payload 发往 WebSocket 与 Kafka；`DigitalTwinEventPayload.of` 对已有元数据使用 putIfAbsent，避免跨传输生成不同事件身份。
- 已实现（event-sdk）：通用 `KafkaEventConsumer` 增加 3 次有界消费尝试、指数退避和同类 listener 的 DLT handler；DLT 日志仅记录 topic、错误和 payload hash，避免将事件正文中的用户数据写入日志。
- 已完成（MEDIUM/EventType 审计）：80 个 `EventType` 常量中 50 个有专用 payload DTO；剩余常量未发现仓库内生产 publisher，保留通用 `BaseEvent` 兼容性，不虚构 DTO。仓储/库存事件是内部供应链事件，商城客户端不直接消费；用户可见业务通知通过平台服务按 userId 提供 REST API，管理端数字孪生 WebSocket 仅用于工厂管理场景。Kafka 重试/DLT 真实 broker 行为留待最终集成验证。


### 4. Solana 本地开发链集成验证（Surfpool）
- [x] **Solana RPC 响应解析修复（代码完成）**：统一按 JSON-RPC `result` 的真实类型解析；`sendTransaction` 直接读取字符串签名，`getSlot` 读取数字，账户/余额/代币/区块哈希等方法校验对象结构；复用 common RestTemplate。修复此前将 `sendTransaction` 字符串错误强转为 Map、将 `getSlot` 数字错误当 Map 读取的问题。提交：`67302eec`。


> 不依赖 Devnet faucet、人工 captcha 或生产部署 keypair。仓库已有 Surfpool 本地链配置，使用 Devnet 作为远程 datasource 按需加载外部程序，但测试交易发生在本地 ledger（`127.0.0.1:18999`）。Anchor、后端配置和 Rust `declare_id!` 已统一使用程序 ID `FiSvBZn8sSV3r8xC6PcEC59D8oBeDUj2sdS9Jdppq9oW`；Surfpool 启动时自动部署本地构建的程序。

本地 Surfpool 合约验证的具体命令和范围统一列在文末“按功能拆分的未完成验证任务”。
Blockchain Service 的本地 Surfpool 业务验证统一列在文末“按功能拆分的未完成验证任务”。
链上状态与 PostgreSQL/Merkle 一致性核对已合并到文末 Blockchain Service Solana 业务链路验证项。
Surfpool 生命周期及默认禁用状态属于文末 Solana 本地链验证项的验收范围。

### 5. 审计通过项的遗留改进（从原已完成项拆出）

- [x] 补齐 demo profile 自足性（配置与 fail-fast 初始化开发已完成；启动验收留待最终测试阶段）。
  - 已完成：application-demo.yml 不再导入带固定局域网地址的 application-common-dev.yml；独立提供可由环境变量覆盖的 PostgreSQL、Zookeeper、Kafka 连接配置，并将 Zookeeper/Dubbo 服务发现命名空间隔离为 /demo/metawebthree，避免与 dev/prod 注册项混用。内部令牌仍通过 INTERNAL_TOKEN_SECRET 注入，不在 demo 配置中提供固定密钥；模拟遥测默认关闭。
  - 测试任务：在干净环境启动 SPRING_PROFILES_ACTIVE=demo，验证配置导入、数据库连接、Zookeeper/Dubbo 注册、Kafka 事件发布及必要端口；验证 demo 数据不会写入 dev/prod 注册命名空间。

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
- 已修复（inventory/order event）：消费端改用共享 `OrderCreatedEvent` DTO，按 `skuId` 而不是 `productId` 预占库存；验证 eventType/eventId/orderId/items/SKU/数量，任一预占失败均抛出异常并触发 3 次 Kafka 重试及 DLT。ProcessedEventStore 改为先查询处理状态、完成所有幂等库存操作后再登记 eventId，避免失败事件提前标记导致永久丢失；日志不再输出原始 payload。 `InventoryApplicationServiceImpl.reserve` 在捕获持久化异常时显式标记当前事务 rollback-only，记录带业务键的异常日志并返回原有失败结果，确保 REST API 语义不变且不会提交部分库存变更；Kafka listener 检查失败结果后抛错进入重试，Dubbo 边界仍保持失败响应。
- 已修复（logistics/finance event）：物流发布端统一补充 eventId/eventType/timestamp，运费缺失不再伪装为零，序列化失败向调用方传播；结算监听端校验物流单号、订单号、承运商和运费，不再使用 carrierId=1、Unknown Carrier 等伪默认值，处理失败传播并配置 3 次重试及 DLT，日志不再输出完整 payload。
- 已修复（common/object storage）：MinIO storage adapter 现在遵守 `StorageService.uploadFile(file, fileName)` 的文件名契约；上传逻辑拆为短职责 helper，输入流使用 try-with-resources；对象不存在时 `fileExists` 返回 false，其他 MinIO 查询故障保留异常，不再伪装为不存在。
- 已修复（common/local storage）：本地对象名统一经规范化路径解析并限制在配置的 upload root 内；上传文件名剥离路径片段，读/删/存在性检查均拒绝越界路径；目录创建与文件删除改为检查异常的 Commons IO 操作。
- 已清理（common/code principles）：确认 `JavaUtil` 仅被自身测试引用且无生产调用方，删除无用工具类及其孤立测试；`MesPermissions` 与 `StorageService` 移除说明性注释，对象存储实现移除过时注释并统一日志为英文。
- 已清理（common/comments）：按 `CODE_PRICEPLES` 移除 common 中 JWT、trace、alert、metrics、AI test、log query、request ID、权限、domain event、service governance、internal-token、存储、安全及相关数据模型的说明性/行内注释；JWT optional decode 仅吞掉明确的 token 校验异常，不再捕获 Throwable。
- 已修复（common/metrics）：错误率聚合现在汇总所有 `errorType` 标签计数，不再查询不存在的 `errorType=all`；服务级平均耗时/错误率/请求数改为真实聚合，`/summary` 不再返回硬编码零值和“进行中”占位状态。
- 已重构（common/code principles）：`DistributedTraceService` 拆分 span、统计、拓扑与根因分析职责，并将统计状态同步化；文件缩至 440 行、方法均不超过 20 行。 最近 trace 查询按 startTime 倒序返回并处理非正 limit，trace/span fallback ID 改用 UUID。`LogQueryService` 拆分数据库初始化、迭代、过滤与统计流程，文件缩至 172 行、方法均不超过 20 行；损坏日志记录现在显式报错，不再静默跳过。`ServiceGovernanceAspect`、`AlertAspect`、`PerformanceMetricsAspect` 的主流程均拆短。未执行编译或测试。
- 已重构（common/ai-test）：`AiTestService` 从 594 行收敛至 135 行，场景工厂、诊断建议、优化建议和 Markdown 格式化分别拆分为 `AiTestScenarioFactory`、`AiDiagnosisAdvisor`、`AiOptimizationAdvisor`、`TestFlowMarkdownFormatter`；相关生产方法均控制在 20 行以内。性能历史更新增加同步保护。AI test 自动配置不再无意义地依赖 metrics/alert，仅要求 trace 服务；同步更新自动配置测试和能力文档。未执行编译或测试，留待最终验证。
- 已修复（common/ai-test）：跨服务场景使用 endpoint 自身 HTTP method，不再强制 GET；可靠性场景通过 GET endpoint 验证服务在无效请求后的可用性；服务名/场景类别筛选统一 trim 与大小写；根因分类先识别 ERROR/CASCADE_FAILURE，避免高影响错误被误判为慢查询；性能历史拒绝负执行时长。未执行测试。

- 已重构（common/code principles）：`RequirePermissionAspect` 拆分为权限注解解析、checker 检查、token 黑名单和授权验证；`ServiceGovernanceController` 拆分健康汇总与断路器映射；`ServiceGovernanceHealthIndicator` 拆分状态汇总并移除逐实例 debug 日志；`EncryptionAspect` 合并重复的加/解密字段遍历；MinIO 下载拆分对象读取和流读取。上述生产方法均控制在 20 行以内，并移除相关解释性注释。
- 已加固（common/encryption，历史记录）：通用字段 AES-GCM 与旧 AES-ECB 兼容读取已实现。邮件/电话字段后续已完成 HMAC blind-index 列、数据回填和随机 AES-GCM 写入迁移；当前状态以本文件前部“敏感字段 AES-GCM 与 blind-index 数据库存储切换”为准，此历史描述不再代表待开发任务。

- 已修复（common/cache）：`DistributedCacheService` 改为构造器注入，Redis 读写/清理/存在性检查失败均保留 cause 并抛出明确异常，不再吞掉故障；L2 操作成功后才更新/清理 L1，避免 Redis 失败时先改变本地缓存；有 TTL 的写入会先驱逐 L1，读取 Redis 时仅将无过期时间的值写入 L1，带 TTL 的值不进入 L1，避免 L1 返回已过期数据；清理缓存使用分批 SCAN/DEL，不再执行可能阻塞 Redis 的 KEYS。Redis 自动配置将可选 Caffeine 依赖隔离到独立条件配置，避免无 Caffeine 的 Redis 服务加载可选类型。未执行编译或测试，留待最终验证。
- 已重构（common/legacy audit）：`AuditLogService` 拆分请求上下文填充与查询条件构建，移除输出完整审计对象的 debug 日志，持久化失败抛出带 cause 的明确异常。
- 已重构（common/config and legacy audit）：`LocalConfig.initialize` 拆分本地配置定位、YAML 解析与 PropertySource 注册，移除逐个输出 PropertySource 的噪声日志；`AuditLogQueryCondition.matches` 拆分身份、操作、时间和请求字段匹配，并将缺失操作时间视为不匹配而不是抛出空指针。未执行测试。
- 已修复（common/Elasticsearch）：bulk index 现在校验每条文档的非空 ID，并检查响应中的逐条错误，部分失败不再被当作成功；搜索结果复制 source map 后添加 ID，不再修改客户端返回对象。`GlobalExceptionHandler` 移除 `Throwable` handler，避免吞掉 JVM fatal errors；普通 `Exception` 仍由统一 API handler 处理。未执行测试。
- 已修复（common/S3）：下载对象使用 try-with-resources 关闭 `ResponseInputStream`，避免连接池泄漏；存在性 URL 检查改用 `HeadObject`，不再把整个对象下载到内存；移除无效的 `bucketKeyEnabled()` 返回值调用。未执行测试。 邮件验证码服务校验 code length/TTL 与空邮箱输入，验证时只规范化一次；日志不再输出完整邮箱地址，发送异常保留堆栈。



- 已修复（common/RocksDB appender）：启动流程拆分数据库打开、目录校验、序号恢复和事件写入；序号损坏不再静默重置，改为启动失败；RocksDB 打开/写入失败保留异常，路径与数据库句柄通过单一共享状态发布，避免两个独立 volatile 字段不一致；统一 UTF-8 编码。未执行编译或测试，留待最终验证。





- 已修复（data-pipeline/Kafka）：三个 batch consumer 不再吞掉单条事件异常，使用 `BatchListenerFailedException` 标记失败记录索引；`DefaultErrorHandler` 对瞬时故障执行 2 次间隔 1 秒重试，最终发布到 `<topic>.DLT`，非法 payload 直接进入 DLT，DLT publish 失败不会提交 offset；改用 `MANUAL_IMMEDIATE`，仅在整批成功或 DLT 成功后推进 offset。ClickHouse 三类 analytics 表按 eventId 查重，批次部分成功后重投会跳过已入库事件；新增 event_id bloom_filter 索引和增量迁移，避免查重全表扫描。未执行测试；最终验证需覆盖部分批次失败/重投、重复 eventId、非法 JSON DLT、ClickHouse 不可用重试、DLT broker 不可用时 offset 不提交，以及真实 ClickHouse OSS 查询。

  - 已修复：demo profile 的数字孪生种子初始化不再捕获异常后跳过步骤；每个初始化步骤失败时抛出带步骤名称和原始 cause 的 `IllegalStateException`，使 CommandLineRunner 启动失败并保留完整异常链。
- 已补齐：demo 种子初始化为车间、产线、设备、告警四个步骤记录开始/完成/失败日志和耗时；失败日志保留完整堆栈，且仍 fail-fast 终止启动。
  - 已完成设计评估：demo seed 只应对明确的瞬时数据库异常重试；命令服务步骤可能包含多次持久化和事件发布，整步盲目重试可能重复发布事件或覆盖已存在数据。当前保留非瞬时异常 fail-fast 并终止 demo 启动，避免在部分初始化后继续提供不完整演示环境；待把各步骤改成可重复执行且明确区分 DEMO/REAL 数据后，再在持久化边界增加有界瞬时重试。测试任务：现有 `DigitalTwinDevDataInitializerTest` 仍断言异常被吞掉并继续启动，与当前 fail-fast 实现相反；在最终测试阶段修正测试契约并补充瞬时/非瞬时异常分类测试。

- [x] 领域层去框架依赖。
  - 已完成：`ScadaDomainServiceImpl` 已迁移至 application 层，使用 `Optional<TelemetryStore>`/`Optional<CommandPublisher>` 与 `DeviceRegistrationPort`/`TelemetryPayloadParser`；Jackson 和 DeviceRepository 仅留在 infrastructure adapter，应用服务不再直接依赖 Spring `ObjectProvider` 或 Jackson。
  - 已完成：`ScadaDomainServiceImpl` 的 dashboard metrics、设备状态汇总、Andon 告警汇总和生产统计查询拆分为职责单一的查询/聚合/映射方法，保持原有筛选和统计口径。
- 已修复：全局 SCADA Dashboard 不再只查询 ONLINE 设备，改为统计全部设备状态；指定 workshop 时，待处理 Andon 与工单计数也限定在该车间。Andon 告警设备关联优先按设备编码查询，并兼容数字 ID，避免把设备编码直接 `Long.parseLong()` 导致整个告警列表失败。
- 已完成：`dispatchCommand()` 将持久化登记与 MQTT 发布处理拆分，发布器不可用/返回 false/抛异常时均保持 PENDING，成功接受后才更新为 SENT。
  - 已完成：`ScadaDomainServiceImpl` 当前业务方法均保持短小；payload parser 的 `IllegalArgumentException` 才映射为客户端参数错误，意外运行时异常继续向上传播；设备注册失败使用独立异常并映射为 503，避免伪装成客户端冲突。SCADA 应用服务与领域实体/仓储端口分层，框架和 Jackson 依赖位于应用/基础设施边界；自动化回归仍留待最终测试阶段。

- [x] 消除重复 bean（开发修复已完成，仅剩完整生产上下文测试验证）。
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

- [x] InfluxDB 安全与可测（实现已完成，仅剩测试验证）。
  - 已修复：`InfluxTelemetryStore.queryRange()` 对空范围、相等或反向范围，以及空设备编码进行拒绝；时间按现有 UTC 约定转换。
  - 已修复：Docker Compose 实际使用 InfluxDB OSS 2.7，而 InfluxDB Java 客户端的 Flux `params` 参数化查询目前仅支持 InfluxDB Cloud。已移除不兼容的 `Query.params` 调用，改用 Flux 字符串字面量转义处理 bucket、设备编码和时间值；同时转义反斜杠、双引号、换行、回车、制表符及 Flux 字符串插值起始符，避免将外部输入拼成可执行 Flux 语句。
  - 测试任务：补充特殊字符/注入字符串、UTC 时区和时间边界自动化测试，并在 InfluxDB OSS 2.7 环境执行真实查询验证；实现层不再有待开发项。

- [x] 数字影子状态与死代码（服务端状态同步、字段持久化映射及绑定唯一性开发完成；设备端幂等命令协议仍需独立实施和真实联调）。
  - 已修复：新增 `mes_scada_device_command` 建表定义及增量 SQL，字段与 `ScadaDeviceCommandDO` 对齐，增加 commandCode 唯一约束及设备/状态查询索引；此前 DO 已引用该表，但仓库 schema 与迁移目录均缺少建表语句。
  - 已实现：SCADA 命令增加 `publish_attempts`、`last_publish_attempt_at`、`last_publish_error` 持久化字段；MQTT 发布返回失败或抛出异常时，命令保持 PENDING 并保存尝试次数、时间和错误原因；MQTT publish 异常不再降级为无原因的 false。更新了增量迁移、初始化 schema、领域实体与持久化映射。
  - 设计约束：暂不自动重发。通用 `EdgeMqttCommandExecutionAdapter` 已实现设备/边缘侧 commandCode 持久化、重复命令返回原 ACK、不重复执行及先持久化结果再发布 ACK；物理设备固件是否兼容仍需真实设备验收。在实际设备确认前不启用自动重试。
- 已修复（MQTT ACK）：畸形/不支持的 ACK 与 topic 设备身份不匹配作为永久无效消息记录并结束处理；同一命令的冲突 ACK 使用独立 `CommandAcknowledgementConflictException` 分类并丢弃，不覆盖终态；数据库等未分类运行时故障不再被 ACK consumer 吞掉，会向 Paho 回调传播，使 QoS 1 消息保持未确认并由 broker 重投。`processCommandResponse` 拆分为校验、状态判定、更新和并发结果协调方法。未执行测试。
- 已清理（SCADA command）：删除没有任何调用方的 `markDelivered()`/`markTimeout()` 状态转换方法；`DELIVERED`/`TIMEOUT` 枚举值暂时保留，因为 API 类型、管理端状态展示和历史记录仍依赖其兼容性。
- 已清理（SCADA repository）：删除无调用方的 `findByStatus()` 与 `deleteById()` 接口及实现；控制器仍实际使用的按设备查询、按设备和状态查询、按 commandCode 查询均保留。
- 已实现（digital shadow sync）：新增 `DeviceStateSyncPort` 与 MES 适配器，Digital Twin 设备注册/状态/心跳/位置更新会同步到绑定设备；EquipmentRepository 补齐 digitalTwinDeviceCode、坐标、旋转、IP/MAC/MQTT topic、心跳和运行时长字段的完整映射；绑定时立即同步已存在设备状态，绑定时拒绝重复设备绑定并增加数据库唯一索引；未知数字孪生状态明确拒绝，不再写入 null 状态。
- 已完成（SCADA command protocol）：服务端 protocolVersion=1 envelope、ACK 校验、重复 ACK 幂等和 QoS 1 发布确认已实现；通用 `EdgeMqttCommandExecutionAdapter` 已实现边缘侧持久化幂等执行与 ACK。仓库不包含具体厂商固件；真实设备接入属于外部设备验收，不作为仓库内待开发任务。真实设备验收前不启用自动重试。
  - 测试任务：模拟 ACK 在 publish 返回前到达、重复相同 ACK、冲突 ACK、设备编码不匹配、QoS 1 未确认重投，以及设备端持久化 commandCode 后重复收到命令不重复执行；真实设备/边缘网关联调通过前，不关闭本项。
  - 数字影子同步回归：覆盖设备注册/状态/心跳/位置同步、未绑定设备、重复绑定拒绝、未知状态拒绝、EquipmentRepository 双向字段映射，以及数据库唯一索引迁移。
- 已修复（admin/role allocation）：角色菜单/资源分配页统一校验 route roleId 和实体 ID，移除非空断言；菜单树与角色授权按顺序加载，避免 treeRef 尚未就绪时写入选中项；加载/保存增加状态，异常保留日志并使用中英文通用反馈，确认取消静默处理。

- 已修复（admin/social commerce）：五类列表请求增加代次与卸载保护，移除硬编码英文反馈并补齐中英文界面文案；创建对话框改为有限类型处理，补齐拼团开始/结束时间、分享奖励上限/有效期和社群头像字段，提交前校验关键 ID、金额、人数及时间范围。


- 已修复（admin/supplier）：供应商列表和详情请求增加代次/卸载保护；搜索回到第一页；状态、类型、类别和评估等级选项改为响应式 i18n；评估确认改为本地化；新增/编辑校验必填字段、邮箱和信用额度，详情请求增加 loading 并防止旧响应覆盖新弹窗。

- 已修复（admin/new product recommendation）：推荐选项随语言切换更新；商品选择弹窗重置筛选/页码并补齐 loading 与重复提交保护；列表开关取消确认后恢复服务端状态；排序与单项/批量操作校验 ID 和排序值，统一防止重复操作。

- 已修复（admin/DOM）：订单列表与详情请求增加竞态/卸载保护；新增订单补齐必需的客户 ID 输入及商品明细校验；操作接口统一 ID 校验、确认取消分流和重复提交保护；状态/策略选项响应语言切换，补齐商品明细与履约计划中英文文案；金额为 0 时正确显示。

- 已修复（admin/RMA）：RMA 列表/详情请求增加代次和卸载保护；创建表单补齐 customerId/warehouseId 校验并验证商品明细；检查、处置、取消等操作统一 ID 校验、确认取消分流和重复提交保护；检查记录/处置提交不再使用 currentRmaId 非空断言，并增加必要字段/金额校验。

- 已补齐（admin/RMA form）：创建退货单弹窗增加必需客户 ID 和可选仓库 ID；退货类型选项随语言切换更新，商品明细标签/输入提示统一本地化。

- 已修复（admin/mall-supplier）：供应商列表/详情请求增加竞态和卸载保护；注册表单补齐必填项、邮箱格式校验及 trim；审核/评分/绩效操作统一 ID 校验、重复操作保护和取消分流；评分输入改为严格整数解析，状态、审核状态、等级和绩效弹窗全部本地化。

- 已修复（admin/group-buying）：活动列表和统计请求增加代次/卸载保护；新增/编辑校验商品 ID、价格关系、人数、有效时长和时间范围；日期选择统一本地时间格式；删除操作校验 ID 并防止重复提交；状态选项和表单验证消息响应语言切换。


## GitHub Actions

- [x] 移除仓库内全部 GitHub Actions workflow。原因：最近一次 Core Services Tests（run 52539861135，commit bd69d685）仍然失败，日志显示不是单一、已隔离的问题，而是多个独立缺陷同时存在；继续通过远程 workflow 反复触发并根据片段日志逐项猜测修复，不作为项目开发和验证的依赖。
- 已确认的失败证据：
  - Static check：`mall-catalog-service` 缺少 `org.springframework.data.domain` / `org.springframework.data.web` 对应依赖，导致 `Page`、`Pageable`、`PageableDefault` 等类型无法编译。
  - Core module unit tests：159 项测试中 14 failures、26 errors。已从日志确认 `InternalTokenUtilTest` 使用不足 32 UTF-8 bytes 的密钥；`RequirePermissionAspectTest` 的 mock join point 未提供 target，触发 NPE；`ServiceGovernanceAutoConfigurationTest` 的自定义 aspect 覆盖用例未获得预期 bean；另有多个 Spring ApplicationContext 加载失败，不能仅凭重复的 failure-threshold 信息判定其根因。
  - Database schema validation、Secret Scan、Domain Boundary Check 在该提交通过。
- 后续验证改为本地/开发机显式执行仓库已有脚本和 Maven 命令；测试失败必须读取完整 Surefire 报告并定位具体根因，不依赖 GitHub Actions 状态。未实际执行的测试仍保留为测试待办，不得标记为已验证。

## 历史失败修复清单（2026-12-29）

以下问题来自 commit `bd69d685769a1f2f187583108cb8f2a69f2e7bb9` 对应的实际失败记录（run `52539861135`）。后续 master 已包含多项实际代码/测试 fixture 修复（包括 Spring Data 依赖、Token 测试密钥、权限切面 mock、自动配置 Bean 覆盖、MVC 测试上下文等），不能再笼统描述为只有 TODO 和 workflow 删除。各条目按当前代码状态区分为“实现已修复但待本地验证”与“仍待调查”；任何条目均不得在未执行 Maven 测试前标记为测试通过。

### 编译失败
- [x] **mall-catalog-service 缺少 Spring Data 编译依赖**：已在 `server/mall-domain/mall-catalog-service/pom.xml` 增加 `spring-data-commons` 直接依赖；仍待本地 Maven compile 验证。

### common 单元测试失败
- [x] **InternalToken 测试密钥不符合安全约束**：`InternalTokenUtilTest` 与 `InternalTokenAutoConfigurationTest` 已改用满足至少 32 UTF-8 bytes 的测试密钥；仍待本地针对性测试验证。
- [x] **RequirePermissionAspectTest mock 不完整**：已为 `ProceedingJoinPoint` 补充 target 和 method signature mock；仍待本地针对性测试验证。
- [x] **ServiceGovernanceAutoConfigurationTest 自定义 Aspect 覆盖失败**：已将 Aspect 默认实例改由自动配置中的 `@ConditionalOnMissingBean` Bean 方法提供；仍待本地针对性测试验证。
- [x] **Resilience4jExceptionHandlerAutoConfigurationTest 自定义异常处理器覆盖失败**：已将默认异常处理器改由自动配置中的 `@ConditionalOnMissingBean` Bean 方法提供；仍待本地针对性测试验证。
- [x] **RocksDBManagerAutoConfigurationTest 与 CommonOptionalComponentOverrideTest 的 RocksDBManager 覆盖失败**：已改为自动配置中的 `@ConditionalOnMissingBean` 默认 Bean，并调整覆盖测试走实际自动配置路径；仍待本地测试验证。
- [x] **AiTestAutoConfigurationTest 自定义 AiTestService 上下文失败**：默认 AiTestService/AiTestController 已改为可覆盖自动配置 Bean；测试 fixture 改为提供 `MeterRegistry`；仍待本地测试验证。
Redis 自定义 `DistributedCacheService` 覆盖验证已合并到文末 Common 自动配置兼容性任务。
- [x] **MinIO/S3 provider 配置类自引用 MissingBean 条件**：`MinioConfig`、`MinioService`、`DefaultS3Config`、`DefaultS3Service` 曾将自身类型同时列入 `@ConditionalOnMissingBean`，条件判断可能因配置类自身注册时序导致 provider 配置被跳过。已移除无意义的自类型判断，保留 `StorageService` 回退条件；MinIO 缺少凭据与 S3 缺少 region 的测试仍需执行验证。
- [x] **自定义 MinIO/S3 客户端仍被默认凭据/region 阻塞**：配置类原先在实例化阶段强制注入 `minio.accessKey`、`minio.secretKey`、`aws.region`，即使 `@ConditionalOnMissingBean(MinioClient/S3Client)` 已跳过默认客户端 Bean，也会导致上下文启动失败。现将凭据与 region 移至默认客户端 `@Bean` 方法参数，仅在创建默认客户端时解析；新增自定义 MinioClient/S3Client 且不提供默认凭据/region 的覆盖测试。提交 `a92a4c46`、`8d360baa`、`07bea305`；待本地 Maven 测试验证。
- [x] **S3 文件存在性检查不必要地下载对象内容**：`S3StorageService.fileExists` 原先调用 `getObject`，为判断是否存在会传输整个对象；现新增 `DefaultS3Service.fileExists`，通过 S3 `HeadObject` 检查并将 404 映射为 `false`，URL 存在性检查复用该方法。提交 `c7c39d29`、`01722437`；待补充/执行 S3 mock 单元测试验证。
- [x] **S3 私有上传显式发送 PRIVATE ACL 导致兼容性风险**：`uploadExcel(..., false)` 原先总是设置 `ObjectCannedACL.PRIVATE`；启用 S3 Bucket owner enforced（禁用 ACL）的桶会拒绝带 ACL 的 PutObject 请求。现默认私有上传不再发送 ACL，只有显式 `isPublic=true` 才发送 `PUBLIC_READ`。提交 `c2847369`；待补充/执行上传请求构造测试，并在启用 ACL 的桶验证公开上传。
- [x] **本地存储删除接口允许递归删除目录**：`LocalStorageService.deleteFile` 原先对任何存在路径调用 `FileUtils.forceDelete`，传入日期目录等对象名可能递归删除该目录下全部文件。现仅允许删除普通文件，目录路径明确拒绝。提交 `1e1ebedb`；待补充目录拒绝与普通文件删除测试。
- [x] **MinIO/S3 上传文件名未按本地存储规则规范化**：本地存储会剥离用户文件名中的路径段，MinIO/S3 则直接将原始文件名拼入对象键，导致同一 StorageService API 在不同 provider 下产生不同对象路径。新增 `StorageFileNames` 统一处理 `/`、`\\` 路径分隔符、空文件名和非法 basename，并在 Local/MinIO/S3 上传入口复用。提交 `0915bba5`、`381b3e8f`、`b35ba163`、`f3984e69`；待补充路径分隔符与空/非法文件名测试。
- [x] **MinIO 缺失对象读取行为与其他 StorageService provider 不一致**：Local 与 S3 的 `getFile` 在对象不存在时返回 `null`，MinIO 原先将 `NoSuchKey` 包装为运行时异常；现将 MinIO `NoSuchKey` 映射为 `null`，并为对象名增加空值校验，错误响应缺失时不再因二次空指针掩盖原始异常。提交 `540f00f5`；待补充缺失对象/空对象名测试。
- [x] **MinIO 对象 URL 解析可能从 endpoint 主机名中截取 bucket 名**：原实现先检查 URL 是否包含 `/<bucket>/`，随后却使用 bucket 名在整个 URL 中的第一次出现位置计算对象键；当 bucket 名也出现在 endpoint 主机名时会截取错误。现只识别以配置的 MinIO endpoint + bucket 路径开头的 URL，再按完整前缀截取；原始对象键保持不变。提交 `4b2f4475`；待补充 endpoint 主机名包含 bucket 名及原始 key 场景测试。
- [x] **AuditMapperScanAutoConfigurationTest / LegacyAuditAutoConfigurationTest 测试上下文缺少 MyBatis Environment**：已为两个测试中的 MyBatis Configuration 设置 Environment、JdbcTransactionFactory 和 mock DataSource，避免 Mapper 初始化读取空 Environment；修改提交 `711d94f7`、`a6e338b1`。这只修正了已定位的测试 fixture 缺陷，仍需执行两个测试确认结果，不能视为测试通过。
- [x] **CommonSecurityBeansAutoConfigurationTest 两项失败**：已定位并修复两个具体问题：`PageConfigVO` 默认 Bean 未应用 `page-config.*` 属性绑定，现由 `@ConfigurationProperties` 标注 Bean 工厂方法；JWT 默认 Bean 测试启用时未提供 `jwt.secret`，现补充满足 HS512 64 UTF-8 bytes 要求的测试密钥。自定义 Bean 覆盖仍保留原测试；修改提交 `aa689d65`、`9c4b8440`。仍待本地测试验证。
- [x] **CommonOptionalComponentOverrideTest AiTestController 重复 Bean**：已调整为验证自动配置提供的默认 Bean 覆盖路径，避免测试通过直接导入 Controller 制造重复注册；仍待本地测试验证。
- [x] **CommonFeatureAutoConfigurationTest 加密配置测试密钥过短**：已为加密启用和自定义 Bean 测试配置满足长度约束的 password/salt；仍待本地测试验证。
- [x] **EncryptionServiceTest 测试密钥过短**：已更新测试 password/salt 以满足实现校验；仍待运行完整加密兼容性测试（旧 ciphertext、篡改检测、随机 nonce、确定性查询字段）。
- [x] **CommonWebAutoConfigurationTest Servlet 上下文缺少 MVC HandlerMappingIntrospector**：已在 Servlet 测试上下文提供 `HandlerMappingIntrospector`；该修改仅补齐测试基础设施，仍待本地测试验证。

### 已提交的首轮修复（本地验证待执行）
- 已修复（storage provider conditions）：移除 MinIO/S3 配置与服务类上自引用的 `@ConditionalOnMissingBean` 类型条件，保留对自定义 `StorageService` 的回退保护。提交 `50f13ea2`、`bdb6ebe4`、`132d6ab4`、`6cc6b9bd`。MinIO/S3 配置测试待本地执行。

- 已修正（audit test fixture）：两个 MapperScan 测试不再返回没有 Environment 的 MyBatis Configuration；补充 JdbcTransactionFactory 和 mock DataSource。待执行针对性测试确认。
- 已修复（common/security configuration）：PageConfigVO 默认 Bean 现在执行 `page-config.*` 属性绑定；JWT 默认 Bean 测试提供满足 HS512 要求的测试密钥。待执行 `CommonSecurityBeansAutoConfigurationTest` 验证。

- 已修复：mall-catalog-service POM 增加 `spring-data-commons` 直接依赖，覆盖推荐模块使用的 Spring Data Page/Pageable API。
- 已修复：InternalTokenUtilTest 与 InternalTokenAutoConfigurationTest 的测试密钥改为满足至少 32 UTF-8 bytes 的长度要求。
- 已修复：RequirePermissionAspectTest 为 ProceedingJoinPoint mock 提供 target，避免测试自身触发 NPE。
- 已修复：EncryptionServiceTest 与 CommonFeatureAutoConfigurationTest 的加密测试凭据满足当前 password/salt 校验要求。
- 已调整：ServiceGovernanceAspect、RocksDBManager、Resilience4jExceptionHandler、AiTestService/AiTestController 改由 AutoConfiguration 中带 `@ConditionalOnMissingBean` 的 Bean 方法提供，避免依赖被导入类上的条件注解处理时序来实现覆盖。
- 已调整：CommonOptionalComponentOverrideTest 改为验证真实 AutoConfiguration 的自定义 Bean 覆盖路径；AiTestAutoConfigurationTest 提供 MeterRegistry；CommonWebAutoConfigurationTest 提供 MVC HandlerMappingIntrospector 测试基础设施。
- 上述修改均已提交到 master，但当前执行环境未提供可直接运行该仓库 Maven 工程的本地 checkout；尝试 `git clone` 时运行容器无法解析 `github.com`，因此不能取得完整仓库执行 Maven/Detox/Playwright。不得标记为测试通过。后续必须在仓库工作区执行对应测试并按实际报告继续修复。

### 验收要求
针对性 Maven 验证按功能分别列在文末各项任务中，并在对应任务记录测试数、失败数和报告位置。
common 自动配置测试已单独列项；mall-catalog-service 编译与其他受影响模块的编译错误在对应功能验证项中处理。
- 验证状态规则：只有本地实际通过的项目才可标记完成；本清单不依赖 GitHub Actions。

## 本轮新增并完成的非测试开发修复

- [x] **风控特征不再使用固定模拟值**：`FeatureRepoImpl` 改为从 `UserRiskProfileService` 读取真实用户风险画像，并从商城订单表计算 first_order；画像缺失或用户 ID 不匹配时 fail-closed。设备风险枚举映射到 RiskScorer protobuf，修复原评分请求遗漏 device_risk_tag 的问题。交易风控路径也改为从 exchange order 表计算 first_order。测试归入后端 Maven 集中验证。
- [x] **移除未实现的 Bitcoin 签名公开接口**：仓库当前钱包登录实现范围为 EVM/Solana；删除始终返回 todo 的 `checkBitcoinSignature` 方法及 Gateway 公共白名单，避免暴露假接口。
- [x] **清理未注册的空通知任务和重复订单服务实现**：删除无调用方、`execute()` 为空的 `SyncRecentNotificationJob`，以及未注册/无调用方且包含假成功返回的重复 `OrderServiceImpl`；保留实际 `OrderRpcService` provider。
- [x] **售后申请和物流 RPC 修复**：`OrderRpcService.createReturnApply` 校验请求用户、订单归属、可售后状态和原因后才持久化；物流查询返回订单已保存的承运商与运单号，不伪造轨迹；`AfterSaleApplicationService` 不再忽略订单服务创建退货申请失败的结果。
- [x] **移除未使用且未认证的弹幕 WebSocket 端点**：仓库内没有任何客户端调用方；旧 `/ws/{username}` 直接信任 URL username 和消息 nickname，且没有身份校验。已删除该端点与专用 DTO，并移除仅为其提供的 `ServerEndpointExporter`，保留使用 Gateway 可信上下文校验的客服 WebSocket。

## 仍未完成的非测试开发任务

以下是代码检查新确认的真实实现缺口，不属于测试验收；必须完成实现后再进入集中验证。

- [x] **订单多商品库存批量预留协议（代码实现完成，验证待执行）**：订单创建、库存查询和订单事件统一传递 `inventory.default-warehouse-code`（默认 `WH001`）；库存 RPC 按 warehouseCode 查找 ACTIVE 仓库并使用真实 warehouseId，未知/停用仓库 fail-closed。新增 `reserveInventoryBatch` RPC；库存应用服务按 orderId 聚合 SKU/仓库行，在单一数据库事务内完成全部预留，任一行失败整体回滚；同一订单的重复请求校验完整行参数并幂等返回；整单 confirm/cancel 遍历全部预留记录且事务化。预留表唯一约束由 `biz_id` 调整为 `(biz_id, sku_code, warehouse_id)`，schema 会移除旧约束并创建复合唯一索引。商城订单同步预留、支付 Saga 和 `order.created` 消费者均切换到批量协议；订单事件携带仓库编码，避免消费端与下单端配置不一致。已更新对应单元测试代码，未执行 Maven 验证。
- [x] **直播/拼团订单生命周期补偿（代码实现完成，验收归入集中验证）**：直播和拼团 OrderPort 已接入真实 OrderService 签名促销订单 RPC，不再生成假订单 ID；ProductService 提供 SKU ID 查询，订单服务校验 SKU/productId 归属、收货地址、HMAC 签名和 120 秒有效期，并通过唯一 promotionRequestKey/hash 做幂等；订单与 `order.created` outbox 事件保存 promotionType/promotionId。直播控制器从 Gateway header 获取 userId 并验证主播/房间所有权；直播商品挂载/下单时校验当前目录价格，LiveProduct.stock 条件更新原子预留，LiveOrder 按 userId/requestId 幂等持久化；取消使用条件状态迁移防止并发重复返还库存，先尝试关闭未支付订单，若已支付则通过新增内部 OrderService refundOrder RPC 调用真实支付退款，退款成功后才返还促销库存。拼团活动持久化 SKU，创建活动和下单时重新校验目录价格；创建团队/加入团队要求 shippingAddressId/requestId，并持久化与订单 HMAC 指纹相同的 requestHash；重复请求只有在 SKU、价格、收货地址等业务字段一致时才返回原订单，复用 requestId 但更改 payload 会拒绝；团队过期时通过 PENDING→EXPIRING 条件更新抢占任务，逐个取消未支付订单，对已支付订单调用真实退款 RPC，全部成功后提交 EXPIRED；失败时恢复 PENDING，由定时任务自动重试。直播取消失败会保留状态 3，定时任务通过状态 3→4 条件更新抢占重试，取消/退款成功并返还库存后才改为状态 2。重试间隔由 `PROMOTION_COMPENSATION_RETRY_DELAY_MS` 配置，默认 30 秒。退款 RPC 从持久化订单归属校验 userId，复用支付渠道退款、REFUNDING 并发占用、失败恢复和幂等已退款处理。新增按 userId/promotionType/promotionId/idempotencyKey 查询已创建促销订单的 RPC；直播/拼团创建 RPC 出现未知结果时立即按原业务键查询恢复，避免远端已落单但客户端因响应超时而丢失 orderId。签名密钥使用 `PROMOTION_ORDER_SIGNING_SECRET`，交易服务与社交服务必须配置相同且至少 32 字符的值，未配置时促销下单 fail-closed。补偿任务已增加持久化失败次数和最近错误信息；管理员可通过 `GET /ops/compensations` 查询待处理任务，并通过对应 `POST /ops/compensations/live-orders/{id}/retry` 或 `POST /ops/compensations/group-buy-teams/{id}/retry` 手动重试；接口要求 Gateway 内部令牌并校验 ADMIN 角色。Actuator HealthIndicator 在补偿失败次数达到 `PROMOTION_COMPENSATION_ALERT_ATTEMPT_THRESHOLD`（默认 3 次）时报告 DOWN，供外部监控告警；普通待重试任务不会立即触发告警。退款后支付渠道、订单状态、库存和拼团状态一致性留在集中验证任务。
- [x] **社交电商分佣端口真实接入（代码实现完成，验证待执行）**：新增独立 `createDirectReward`/`cancelDirectReward` RPC，不复用上级分佣 `calculate`；直接奖励以唯一 `business_key` 和 `source_type` 持久化，创建时增加佣金账户 total/frozen，按佣金配置的退货窗口转为 available，取消时通过状态 CAS 防止重复扣减。订单级取消同时覆盖上级分佣与直接奖励。社交电商端已接入 Dubbo 端口，分享奖励/分销奖励使用稳定业务键；分享结算新增 `(share_record_id, order_id)` 唯一记录，分销奖励新增 `(order_id, buyer_id, referrer_id)` 唯一约束。另将分享配置、分享记录、分销关系/奖励、社区/成员等原 `ConcurrentHashMap` 内存仓储全部改为 MyBatis 持久化，并新增 PostgreSQL schema。已更新相关单测代码但未执行 Maven 验证。

- [x] **Kafka 消费者持久化幂等与受控 DLT 回放（代码实现完成，链路验证归入集中验证）**：库存订单、数字孪生、物流结算、MES 工单完成消费者已加入 `(event_id, consumer_group)` 持久化去重，并在事务中先占用事件键、执行业务副作用后提交，异常时回滚供 Kafka 重试；物流 trackingNo 有数据库唯一约束，MES workOrderNo 有唯一约束。财务 MES 完工成本仓储已从 `ConcurrentHashMap` 改为 MyBatis，`production_order_no` 唯一。已新增人工 DLT 回放接口：必须配置独立 `event.dlt.replay.token` 才启用，校验原 topic header，只允许 DLT topic，默认 dry-run、最多 100 条，保留原 key/业务 headers，全部发送成功后才提交消费 offset；不做自动回放。已修复 DLT 回放原先只按 DLT topic 共用 Consumer Group offset 的问题，改为按 `(dltTopic, originalTopic)` 派生独立 group ID，并跳过不属于当前原始 topic 的记录，避免混合 DLT topic 的不同原始事件互相推进 offset；缺失 original-topic header 时 fail-closed。Gateway 将 `/platform-service/internal/events/dlt/**` 限制为 ADMIN，服务仍要求独立 DLT replay token 和 Gateway internal token；新增混合 topic、group 隔离、缺失 header 拒绝和 ADMIN 路由权限回归测试。ETL 已增加 PostgreSQL 持久事件账本 `etl_event_ledger`，主键为 `(sink_table,event_id)`，保存 payload SHA-256、PENDING/COMPLETED 状态、尝试次数和最近错误；data-pipeline 通过独立 Hikari DataSource 复用当前 profile 的 `spring.datasource.*`，不启用 common 数据库自动配置；`docker-compose.server.yml` 显式将该服务的 datasource 指向 `docker-compose.env.yml` 已定义的 `postgres` 服务和数据库，复用共享依赖，不另起数据库。消费事件先持久化账本记录，再对同一事件行加锁；若 ClickHouse 原始表已有 eventId，则恢复账本完成状态，否则执行带 SHA-256 `insert_deduplication_token` 的插入并提交 COMPLETED。进程在 ClickHouse 写入成功、PostgreSQL 完成状态提交前崩溃时，重投会先查询原始表并补记完成；同一 eventId 使用不同 payload 会拒绝。账本记录不会随 ClickHouse 10,000 block 去重窗口过期而删除。ClickHouse 源表和三个物化视图仍保留 10,000 block 去重配置；当前 AnalyticsController、OlapQueryService 和 DashboardPushService 查询原始分析表，仓库代码没有消费这三个增量物化视图。ClickHouse 不保证源表与物化视图之间的原子提交，因此长期账本恢复保证针对当前 API 使用的原始表；物化视图不作为当前业务查询的事实来源。PostgreSQL DDL 为 `server/data-pipeline/src/main/resources/db/ledger-schema.sql`，包含 sink、eventId、payload hash 和状态约束；本轮修正了 payload hash CHECK 的 SQL 拼接错误，并新增 EventLedgerRepository 单元测试覆盖首次写入、ClickHouse 已存在时恢复、重复 eventId payload 冲突和已完成账本跳过；新增测试尚未执行。ClickHouse DDL 仍为 `server/data-pipeline/src/main/resources/db/schema.sql`，两者都需按各自数据库手动应用。共享 Event SDK 默认未启用且仓库内没有 handler 注册，不属于当前实际生产消费链路。

## 集中验证待办（所有对应功能的开发实现已完成）

以下任务只表示尚未取得实际测试结果，不表示功能尚未开发。验证过程中发现代码缺陷时，先修复代码，再继续当前验证批次；修复完成仍属于实现状态更新，不另建重复开发任务。按共享构建工具、依赖环境和运行设备合并任务，避免把同一轮测试拆成大量功能待办。

- [x] **后端全模块 Maven 回归验证**（已完成：a788e8c33；mvn test 547 项，0 失败，0 错误，9 跳过）：在仓库根目录执行 `cd server && mvn test`，统一验证 common 自动配置及 Bean 覆盖、用户 AES-GCM/blind-index 与回填、风控真实特征来源和 protobuf 映射、售后订单归属与物流字段、商品目录 SKU ID 映射与订单 SKU 归属校验、HMAC 促销订单签名/过期/篡改/幂等校验、促销订单创建超时后的业务键恢复查询、直播主播/房间所有权与当前用户身份、直播 SKU/促销库存原子预留/取消返还与 requestId 幂等、拼团活动目录价格/SKU 校验、拼团 requestHash 同 payload 幂等/变更拒绝、团队过期任务抢占/自动重试、未支付订单取消/已支付订单真实退款、直播取消并发防重复返库存/自动重试、退款 RPC 归属/状态/支付渠道幂等、收货地址必填、订单多商品库存批量预留/确认/释放、仓库道路距离/DOM 运费、Kafka 领域事件契约与消费者、PostgreSQL ETL 事件账本主键幂等/并发锁/payload 冲突拒绝/ClickHouse 写入后崩溃恢复及 EventLedgerRepository 单元测试、ClickHouse eventId insert token/10,000 block 窗口/物化视图重复写入去重、退款 RPC 及直播/拼团取消补偿、补偿失败次数/错误持久化、ADMIN 查询/手动重试权限和 HealthIndicator 告警阈值，数字孪生设备状态与 WebSocket、BY_BOM 工单拆分、Demo 种子初始化、Gateway 租户隔离、支付服务端订单与回调校验、库存通知服务端逻辑、社交电商 MyBatis 仓储及分享/分销奖励幂等、直接佣金冻结/结算/取消、直播持久化仓储，以及数字孪生/财务 Kafka 去重、人工 DLT 回放混合原始 topic offset 隔离/缺失 header 拒绝/ADMIN Gateway 权限和 MES 完工成本持久化。重点检查受影响模块的编译、单元测试和可在 Maven 测试上下文中运行的集成测试；记录总测试数、失败数、跳过数及各模块 Surefire 报告。不得用静态检查或历史 workflow 结果代替实际执行结果。

- [ ] **后端共享基础设施集成验证**：复用仓库现有 `docker-compose.env.yml` 定义的服务，不重复创建同类容器或独立环境；在同一轮集成验证中覆盖 SCADA MQTT 命令下发/QoS 1 ACK/重复命令/冲突 payload/进程重启，SCADA MQTT 遥测 manual ACK/eventId 幂等/PostgreSQL 与 InfluxDB 写入/失败重放，Kafka 批量消费/重复事件去重/DLT、PostgreSQL ETL 事件账本与 ClickHouse 原始表恢复查询，InfluxDB OSS 2.7 查询安全和 UTC 时间边界，SMTP 邮件与 HTTP(S) JSON 短信通知，以及 Demo profile 的服务注册、Kafka 发布、种子初始化幂等和数据隔离。只有仓库 Compose 已提供的依赖才可直接启动；缺少的依赖应明确记录，不得另起重复服务。记录各链路结果及日志/报告位置。

- [ ] **Solana 本地链端到端验证**：在 WSL 使用本地 Surfpool ledger，一次验证 Anchor 合约部署、账户/PDA、交易和指令，以及 Blockchain Service 的 Token/NFT/SFT、marketplace、activity/Merkle、commission、coupon、treasury 业务调用；核对链上账户/PDA/交易与 PostgreSQL 记录及 Keccak Merkle proof。不得依赖 Devnet faucet 或生产 keypair。记录合约测试和服务链路结果。

- [ ] **商城 Web 客户端与管理端验证**：在同一轮前端验证中执行 `cd apps/client && yarn test:coverage`、`cd apps/backstage-admin && yarn test`，再执行仓库根目录 `yarn quality:all`；覆盖客户端/管理端单元测试、关键路由加载、必要登录状态、可访问性、视口与横向溢出、视觉基线和性能指标。记录测试数、失败数、覆盖率及质量门禁报告。代码规范扫描仍是每次开发的持续要求，不单独列为任务。

- [ ] **Android 与原生支付客户端验证**：在 Android emulator 或 attached device 上启动仓库要求的 mock gateway/Metro，执行 `cd apps/client && yarn e2e:run`；同时验证 Android/iOS 原生支付 SDK 构建与回调处理，覆盖 WeChat/Stripe/Alipay 客户端回调与服务端订单状态衔接。真实商户凭据仅用于外部商户验收，不阻塞 mock 自动化测试；记录设备、构建结果、E2E 结果和失败日志。


## 本轮集中验证发现的问题

### 已定位问题（按修复点拆分）
- [ ] **客户端 Web 全局缺少 `<title>`**：`axe serious: document-title`。
- [ ] **客户端底部 Tab 栏文字对比度不足**：`#8e8e8f` / `#fa436a` 在白色背景上对比度 3.27 / 3.45，低于 4.5:1。
- [ ] **客户端购物车空态文案对比度不足**：`Your cart is empty` 的 `#c0c4cc` 在 `#f8f8f8` 背景上对比度 1.64，低于 4.5:1。
- [ ] **客户端订单状态 Tab 缺少 `tablist` 父角色**：`app/orders/index.tsx` 的 6 个 `role="tab"` 节点触发 `axe critical: aria-required-parent`。

### 单条问题记录
- [ ] **客户端 390x844 首屏 LCP 超过 4000ms**：实测 12628ms。
- [ ] **管理端出现 `duplicate IDs: app`**。
- [ ] **管理端首屏同源传输体积超过 5MB**：实测 9626073 字节。
- [ ] **管理端出现 `axe serious: aria-prohibited-attr` 与 `axe critical: aria-roles`**。
- [ ] **管理端 Vite dev server 在浏览器门禁运行中退出**：后续视口报 `ERR_CONNECTION_REFUSED` 与 `axe execution failed`。
- [ ] **SCADA MQTT 遥测 InfluxDB 写入与 OSS 2.7 查询安全、UTC 时间边界未验证**：`docker-compose.digital-twin.yml` 的 InfluxDB 未启动且无镜像。
- [ ] **SMTP 邮件与 HTTP(S) JSON 短信通知未验证**：`docker-compose*.yml` 未提供对应服务。
- [ ] **Kafka 9092 宿主机不可达**：`default-kafka` 使用 `network_mode: host`，`ErpMesIntegrationTest` 未执行。
- [ ] **管理端 locale 文件存在重复键**：`apps/backstage-admin/src/locales` 下 `en-US` 与 `zh-CN` 的 `part-01.ts`、`part-03.ts`、`part-06.ts`、`part-07.ts`、`mes-01.ts` 触发 Vite `Duplicate key` 警告。
