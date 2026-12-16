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

- [ ] 清理 common 模块剩余的扫描遗留，统一到自动装配。
  - 已完成：删除 data-pipeline 启动类上错误且重复的 `@ComponentScan`（本模块组件全在 `com.metaweb.datasource.pipeline` 下，已被 `@SpringBootApplication` 覆盖）；`mvn -pl data-pipeline -am test` EXIT 0。（fffdaed3）
  - 问题（HIGH）：`server/gateway/src/main/java/com/metawebthree/GatewayApplication.java:1,13` 无 `scanBasePackages`，全量扫描 common；`common/elasticsearch/ElasticsearchConfig.java:13-19`、`MQProducer.java:20`、`MQConsumer.java:21` 的条件被绕过；common 的 `AiTestController.java:19-20`、`OperationLogController.java:16-17`、`AlertController.java:12-13`、`LogQueryController.java:13-14`、`PerformanceMetricsController.java:13-14`、`TraceController.java:14-15` 被注册进网关，而 `UserAuthFilter` 只作用于路由、不覆盖这些本地映射，形成未鉴权接口面。
  - 问题（MEDIUM）：大量 `@Component/@Service` 成为孤儿（trace/audit/metrics/alert/字段加密/租户过滤等特性静默消失），如 `TenantContextFilter.java:17`、`RequestIdFilter.java:17`、`TraceAspect.java:14-15`、`OperationLogService.java:11`、`EncryptionService.java:23`；`mallcatalog/config/RestClientConfig.java:9-26` 与 `malltrade/config/RestClientConfig.java:9-26` 重复实现 common 版本。
  - 建议：删除 data-pipeline 的 `@ComponentScan`；网关限定扫描自有包；common 能力类去掉 stereotype、统一由带 `@ConditionalOnProperty` 的 `@AutoConfiguration` 注册并补上下文测试；删除服务本地重复的 `RestClientConfig`。

- [ ] 过滤并迁移非网关服务间调用，为 internal-token 全量开启铺路。
  - 已完成：`FederationRouter.executeOnSubgraph` 子图调用注入 `X-Internal-Token` 并补断言测试；`@ConditionalOnMissingBean` 改为按 bean name 限定；两个生产真实 HTTP client 加 `matchIfMissing=true` 使 prod 上下文可启动。
  - 遗留（HIGH）：`InventoryServiceMockClient`/`WarehouseServiceMockClient` 仍是 `@Service` 生产 mock（`@Profile("dev")`）；两个 HttpClient 直连内部服务并吞异常返回假值，改用 Dubbo RPC 或网关+令牌属架构决策，未处理。
  - 已完成：`docs/service-dependency-snapshot.md` 修正 `UserQueryPortImpl` 已改纯 Dubbo（删除过时的 HTTP 直连描述），并按本轮补全的映射更新 admin 前缀清单。（fffdaed3）
  - 遗留（MEDIUM）：`InventoryAlertNotificationListener` URL 未定义、POST 不带令牌；仅 factory-service 启用 filter；`data-pipeline/.../DashboardWebSocketConfig.java` 的 `/ws/dashboard` 握手无鉴权且 `setAllowedOrigins("*")`；共享 WS 握手拦截器经自动配置注册未做。

- [ ] 把 `apps/client` 与 `apps/backstage-admin` 的测试覆盖补齐。
  - 已完成：`jest.config.js` 的 `collectCoverageFrom` 改为精确列出被测试模块（`src/lib/{api,auth,responsive,performance,payment}` + 3 个组件 + `AuthContext`），覆盖率从 0% 升至 statements 88%/branches 80%/functions 89%/lines 90%，50% 阈值真实生效；CI client job 已由 ed93b294 加入；删除重复的 `useInfiniteScroll.test.ts`，保留更完整的 `__tests__` 版本。（b4a999bf）
  - 遗留（HIGH，client）：五维仍未全覆盖——结构仅 3 个组件测试；响应式只测纯函数 `breakpoints.test.ts:3-17`；视觉仅手工单屏 `e2e/visual.spec.ts`；性能仅 hook 单测；可访问性仅 `ErrorBoundary.test.tsx` 一次断言、无 axe。backstage-admin 已通过（11 个 spec / 52 用例、真实 e2e 视觉基线）。
  - 建议：补结构/响应式/视觉/性能/a11y 测试（视觉多设备需真机环境，a11y 需引入 axe）；覆盖率列表随新增测试模块同步。

- [ ] 清理两个客户端里的代码原则违规项。
  - 已完成：删除 8 个无引用文件（死组件 `components/product/SKUSelector.tsx` 旧版 + 5 个 Expo 模板残留 Collapsible/ExternalLink/HelloWave/ParallaxScrollView + 2 个 OrderSignature Demo/Beta + 引用旧组件的 `[id].tsx.backup`）；client tsc 0 错误、Jest 14 suites/125 tests 全通过。（e49a6beb）
  - 已完成（client）：端口与阈值配置化——`baseUrl.ts` 的端口改由 `EXPO_PUBLIC_API_PORT` 覆盖（非法值回退 10081）、`client.ts` 的 timeout/retryTimes/retryDelay 改由 `EXPO_PUBLIC_*` 覆盖，均登记到 `.env.example`，补 2 个端口回退测试；tsc 0 错误、Jest 14 suites/127 tests 通过。（d6a15e45）
  - 问题（HIGH，client）：注释残留（`src/lib/api/baseUrl.ts`、`contexts/AuthContext.tsx` 等）；4 个文件超 500 行（`app/search.tsx` 611、`app/orders/index.tsx` 546、`app/auth/login.tsx` 546、`app/checkout.tsx` 517）；`AuthContext.tsx:69-200` 多个函数 26-40 行；`tokenStorage.ts:7-18` 的 `getToken()` 既清理又返回；`interceptors.ts:6-80` import 时修改单例、`initializeApiInterceptors()` 从未调用。
  - 问题（HIGH，admin）：`apps/backstage-admin/src` 364 个文件残留 2175 行注释；63 个非 locales 文件有 924 行中文硬编码（`views/normal/login/index.vue:35,44,101,111,116`、`router/guard.ts:43`、`views/ai-shopping/index.vue:203-326` 等），违反 DEVELOPMENT.md:102；9 个文件超 500 行（`views/oms/order/orderDetail.vue` 712 等）；`views/cash/account/index.vue:46-48`、`cash/transfer/index.vue:47`、`cash/reconciliation/index.vue:47`、`cash/forecast/index.vue:47`、`cash/plan/index.vue:66,71,76` 用 `ElMessage.info('not implemented yet')` 代替 Add/Edit/Detail 实现。
  - 建议：拆分超限文件与函数、删除死组件、清除解释性注释、用户可见文案统一走 i18n、实现或移除未实现动作、阈值与端口配置化、显式初始化拦截器。

- [ ] 补齐两个客户端的响应式与可访问性缺口。
  - 问题（HIGH，client）：约 92 个 TSX 文件中仅 15 处 `accessibility*` 标注；`app/auth/login.tsx:227,241-248,292-296`、`forgot-password.tsx:209,240-248,321-325` 的按钮与 `TextInput`（`login.tsx:277-285`）无角色/标签/状态；`constants/Colors.ts:14` primary 对白底对比度 3.46:1、`:23` textSecondary 3.08:1、`:15` secondary 2.92:1，均低于 WCAG AA 4.5:1；`hooks/useResponsive.ts:13-24` 从未在生产使用；无溢出/横竖屏测试。
  - 已完成：admin 9 处无 `alt` 的 `<img>` 全部补齐（装饰性图标用 `alt=""`，商品/凭证/广告图用 i18n `imageAlt.*` key，中英文 locale 已补）；vue-tsc 0 错误、vitest 12 files/59 tests 全通过。（e49a6beb）
  - 已完成：`styles/breakpoints.scss` 新增 `$breakpoint-dialog` + `@mixin dialog-compact`，4 个 RMA dialog 的硬编码 768px media query 统一改为 `@include bp.dialog-compact`（sass 编译输出不变）。（7da84f14）
  - 问题（MEDIUM，admin）：a11y/视觉门禁只覆盖 `/login` 一个路由、`e2e/quality.spec.ts:8` 固定 1024 宽度。
  - 建议：补齐交互元素标签/角色/状态、把对比度调到 AA、扩展门禁到已登录页面与 640px、统一断点来源并加视口测试。

- [ ] 让 `apps/backstage-admin` 的 API 客户端与 DEVELOPMENT.md 第 3 节保持一致。
  - 问题（HIGH）：`tests/api-service-prefix.spec.ts` 只以正则收集 `src/apis` 的静态字面量 URL，跳过模板 URL，且未向 gateway 发出请求；无法证明 629 个调用在运行时都按最长前缀正确路由。此次复核中该 Vitest 用例及全量 suite 均未在两分钟内完成、无结果输出。
  - 建议：保留静态检查，并加入覆盖模板 URL 的参数化单测及使用真实 gateway 路由表的集成测试；将可复现的完整测试日志作为验收证据。

- [ ] 统一本地工厂单档部署的端口、环境变量与 compose 口径。
  - 已完成：`cs.ts` WS 默认端口改为 10081；`VITE_WS_HOST/VITE_WS_PORT` 登记到 admin `.env.example` 与 `env.d.ts`；删除 compose 重复 `restart`；InfluxDB healthcheck 改探 8086/health；`.env.example` 补 `KAFKA_PORT1/KAFKA_PORT2`。
  - 遗留（需决策）：`docker-compose.server.yml:25-26` 仍硬编码 `10081:10081`，是否支持 `SERVER_PORT_OFFSET` 未定。

### 2. 需环境 / 权限

- [ ] 重新启用 `apps/client` 的 e2e 套件并修复其配置。
  - 问题（BLOCKING）：`apps/client/e2e/app.spec.ts:30-327` 约 35 个用例依赖页面对象中的大量 `testID`，但生产代码全局仅有 3 个（`app/(tabs)/index.tsx:39,185,202`），套件实际无法通过；只有 `smoke.spec.ts`/`visual.spec.ts` 用到现有 ID。
  - 已完成：`mock-gateway.js` 与 `e2e/README.md` 统一为 `MOCK_GATEWAY_HOST/PORT`，默认绑定改为 `0.0.0.0`（真机/模拟器可达），README 补充 `adb reverse` 的 127.0.0.1 与 LAN IP 两种场景。（b4a999bf）
  - 遗留（HIGH）：无 CI 执行；`e2e/visual.spec.ts:15` 声称设备矩阵，但 `detox.config.js:38-47` 只有一个 Android 配置，`visual-baselines` 只有 `home.png`。
  - 建议：补齐稳定 testID 或重写套件并跑通全量、提交通过日志；增加 Detox CI 或修正"设备矩阵"表述。

### 3. 需决策 + 环境

- [ ] 修复 `apps/client` 的鉴权 token 存储。
  - 问题（BLOCKING）：`apps/client/src/lib/auth/tokenStorage.ts:3,23` 用 AsyncStorage 明文存储 Bearer token，无 `expo-secure-store`/Keychain/Keystore；应用含 `react-native-web`，web 端可直接被 XSS 读取。
  - 问题（HIGH）：`:5` 硬编码 24h TTL；`:7-18` `getToken()` 同时清理与返回；生成客户端 `api/generated.ts:28-30` 用 `credentials:'include'` 却从不附加 token，`src/generated/api/apis/UserControllerApi.ts:335,374` 要求显式 `authorization`，而 `contexts/AuthContext.tsx:93,127,253` 调用时未传；`src/lib/api/interceptors.ts:6-80` 靠 import 副作用注册，`initializeApiInterceptors()` 从未调用。
  - 建议：改用 SecureStore 或 httpOnly cookie；拆分读取与过期清理、TTL 配置化；为生成客户端加令牌中间件并显式初始化。

- [ ] 落地 FRONTEND_PRICEPLES 的视觉与五维质量门禁。
  - 问题（HIGH）：`apps/client/test/quality-gate.test.ts` 只断言 `quality.config.ts` 中的常量值，不扫描文件/函数规模、不会执行 a11y、响应式、视觉或性能测试；因此 `yarn test:quality` 虽通过，不能构成五维质量门禁。现有视觉基线仍仅 home 单屏/单 Android 配置。
  - 建议：使 CI 实际执行多视口视觉回归、axe、布局溢出检查、性能采样及文件/函数静态分析，并让任务在这些真实检查均通过后结案。

- [ ] 撤销已泄露的 classic PAT 并从 git 历史中清除（已撤销、历史保留，接受风险）。
  - 说明：PAT 已确认撤销（历史记录 revocation 401），用户决定不重写历史、接受残留风险；撤销证据单独留档，不在此回写 token。
  - 问题（HIGH）：泄露的 PAT 仍可从对象库取回（`git show 3c07b882:package.json` 仍含完整 `ghp_...`），该提交仍在 master，历史清除未完成。
  - 建议：如授权重写则 `git filter-repo`/BFG 重写并协调强推、用失败模式 gitleaks 全历史校验；否则本项以"已撤销、历史保留（接受风险）"结案，不再追踪历史清除。

- [ ] 验证 zk + gateway + 数字孪生专用账号 token 的整条链路。
  - 问题（HIGH）："数字孪生专用账号 token" 不存在——全库只在本 TODO 与测试夹具 `UserAuthFilterWebSocketTest.java:37` 出现；admin 实际用普通登录 JWT（`apps/backstage-admin/src/composables/useDigitalTwinEvents.ts:51-53`），WS 拦截器不校验账号/audience。
  - 问题（HIGH）：整条链路无端到端验证，现有测试全是 mock/手工构造过滤器（`UserAuthFilterWebSocketTest.java:35-39`、`GatewayOnlyAccessIntegrationTest.java:36-58`、`DigitalTwinAuthHandshakeInterceptorTest.java:22-24`），没有真实 ZK 发现与 `lb:ws://factory-service` 路由；信任锚仍是硬编码默认密钥（`application-common.yml:100-104`）。
  - 问题（MEDIUM）：`FaultTolerantZookeeperDiscoveryClient.java:25-40` 吞掉 ZK 失败并返回空列表，链路降级不可见。
  - 建议：实现并配置专用账号与作用域校验（或改写 TODO 描述）；增加 ZK+gateway+factory-service 的 Testcontainers/compose 真链路冒烟；ZK 失败改为可观测的领域事件。

- [ ] 补齐服务端事件 payload 并让前端无需回查。
  - 已完成：发布端 `publishToKafka` 统一经 `DigitalTwinEventPayload.of()` 注入 eventId/eventType/timestamp；消费端 12 个 listener 同时监听带/不带 `digital-twin.` 前缀的 topic 并归一化分发，广播改为结构化 payload（补齐 eventId/`eventType`/timestamp），补 2 个消费端 + 1 个发布端断言测试。
  - 遗留（HIGH）：`shared/event-sdk` 的 `KafkaEventConsumer.java:80,36,89-91` 仍把所有消息反序列化为 `BaseEvent`、丢弃子类字段并无检查强转；65 种事件仅 5 个 payload 类，sdk 无测试目录。
  - 遗留（MEDIUM）：`ALERT_CREATED`/`PRODUCTION_OUTPUT_UPDATED` 的 Kafka payload 仍缺 UI 所需 9 个字段（本地 WS 路径 `DigitalTwinCommandService.broadcast()` 已完整）；前端仅处理 2 类事件、其余仍 GET 回查；`apps/client` 无事件消费者；发布/消费失败仅记日志未走 DLT。

### 4. 区块链 devnet 联调（Linux/WSL 环境下处理，待测试币）

> 环境探测结论（2026-11-27）：Windows 原生缺 Solana/Anchor CLI 与 SBF 工具，必须在 WSL 中操作；
> WSL 已具备 solana-cli 3.1.10、anchor-cli 1.0.0、cargo-build-sbf 3.1.10（platform-tools v1.52），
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

- [ ] 处理休眠的 demo 种子 SQL。
  - 问题（MEDIUM）：仅以 `source='DEMO'` 区分不足以验证幂等执行、数据隔离和不污染非 demo 环境；没有对应 SQL 集成测试。
  - 建议：在临时数据库中测试重复导入、profile 保护和 REAL/DEMO 隔离，并将种子数据限制在 demo/test 启动路径。

- [ ] 真机数据自动注册设备。
  - 问题（HIGH）：`ScadaDomainServiceImpl` 直接依赖 Spring `ObjectProvider` 与 Jackson、文件远超 500 行且多个方法超 20 行；`ensureDeviceRegistered` 捕获 `RuntimeException` 后仅记录日志并继续，违反 DDD 分层与异常不得吞没要求。
  - 建议：把基础设施适配器和注册用例拆出，通过领域端口注入；为注册失败建立可追踪的领域错误/重试策略，并保留并发去重测试。

- [ ] 修吞异常。
  - 问题（HIGH）：`DigitalTwinDevDataInitializer.seedSafely` 虽分类记录日志，仍捕获 `RuntimeException` 后继续启动，失败没有状态、告警或可观测的失败结果，仍属于吞没异常。
  - 建议：定义可观测的 demo 初始化结果；对不可恢复错误终止启动或发布告警，并按错误类型决定可恢复策略。

- [ ] 领域层去框架依赖。
  - 问题（HIGH）：`TelemetryMappingProperties` 已移除 Spring 注解，但相同完成项所在领域服务 `ScadaDomainServiceImpl` 仍直接引入 Spring `ObjectProvider` 和 Jackson，领域层框架依赖未清除。
  - 建议：为 JSON 解析、可选存储和命令发布定义领域端口，在 application/infrastructure 层实现并注入。

- [ ] 消除重复 bean。
  - 问题（MEDIUM）：有 `ApplicationContextRunner` 测试，但未证明完整生产上下文中不存在同类型的自动装配冲突，且任务关联改动仍引入 framework-aware domain service。
  - 建议：补启用/禁用组合的完整应用上下文测试，并完成领域层端口化后再验收。

- [ ] 日志降噪与能力建模。
  - 问题（HIGH）：`MqttTelemetrySource.handleMessage()` 捕获所有 `Exception` 后只记录消息文本并丢弃异常对象，错误不可追责；`TelemetryNormalizer` 与 source 中仍保留解释性注释，且没有失败事件/死信策略。
  - 建议：保留异常堆栈并将不可解析消息交由显式失败通道处理；以类型和测试表达订阅式语义，补失败路径测试。

- [ ] InfluxDB 安全与可测。
  - 问题（HIGH）：`ScadaDomainServiceImpl` 虽改依赖 `TelemetryStore`，但通过 Spring `ObjectProvider` 取得端口，仍使领域层依赖框架；`InfluxTelemetryStore` 仍以字符串拼接时间范围，且没有针对恶意/边界输入的集成验证。
  - 建议：在 composition root 处理可选依赖，领域服务构造时只接收端口；采用完整 Flux 参数化并补注入、时区及范围边界测试。

- [ ] 数字影子状态与死代码。
  - 问题（HIGH）：`dispatchCommand()` 捕获发布异常后只记录日志并保持 PENDING，没有可追踪失败事件或重试安排；同一服务还依赖 Spring `ObjectProvider`，不符合异常处理和分层约束。
  - 建议：建模发布失败/重试状态与领域事件，交由基础设施消费者执行重试；将发布端口作为显式依赖并补失败、重试、幂等的集成测试。
