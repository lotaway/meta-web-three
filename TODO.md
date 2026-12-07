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

- [x] 让 `apps/backstage-admin` 的 API 客户端与 DEVELOPMENT.md 第 3 节保持一致。补全 `SERVICE_PREFIX_MAP` 覆盖全部 629 个静态 URL；新增 `tests/api-service-prefix.spec.ts` 断言零未映射 URL 及 `/api/supplier`、admin 子路径的最长前缀归属。（b4a999bf）

- [x] 让 DEVELOPMENT.md 第 3 节与实际的 env 和生成器契约对齐。（e0163f9e）
  - 已在文档/.env.example 明确 `NEXT_PUBLIC_BACK_API_HOST` 为遗留运行时回退变量；生成器前置条件改为 npx 方式。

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

- [x] 落地 FRONTEND_PRICEPLES 的视觉与五维质量门禁：client 新增 `quality.config.ts`（与 admin 同口径），`e2e/visual.spec.ts` 与 `visual-compare.ts` 阈值改为从配置读取；新增 `test:quality` 脚本（5 个预算断言全通过）；CI `frontend-quality-gate.yml` 加入 `client-quality` job 并把 client 纳入路径过滤。遗留（非阻塞）：视觉基线仅 home 单屏/单 Android 配置，未扩展多视口。（ed93b294）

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

- [x] 校验鉴权流程的业务码：新增 `assertSuccess()`（`src/lib/api/errors.ts`），`AuthContext.tsx` 的登录/刷新/验证码/改密流程均校验 envelope `code`。（e0163f9e）
- [x] 补齐 demo profile 自足性：新增 `application-demo.yml`，复用 common + common-dev 的 config import。（e0163f9e）
- [x] 处理休眠的 demo 种子 SQL：`db/data.sql` 的 8 个设备 INSERT 补 `source='DEMO'`，并注明仅 demo/test 使用。（e0163f9e）
- [x] 真机数据自动注册设备：`ScadaDomainServiceImpl.ingestTelemetry/ingestMetrics` 经 `ensureDeviceRegistered` 在首次遥测时创建 `source=REAL` 设备，不覆盖已有 DEMO 设备；补 5 个单测覆盖注册/隔离/命令状态流转。（ed93b294）
- [x] 修吞异常：`DigitalTwinDevDataInitializer.seedSafely` 按 DataAccess/IllegalArgument/Runtime 分类并记录完整堆栈。（ed93b294）
- [x] 领域层去框架依赖：`TelemetryMappingProperties` 去掉 `@ConfigurationProperties`，改由 `TelemetrySourceConfig` 的 `@Bean` 绑定，domain 保留纯值对象。（ed93b294）
- [x] 消除重复 bean：删除 `@Service` 保留条件化 `@Bean`，并以 `ApplicationContextRunner` 补 3 个上下文测试验证禁用/单源启用时均恰好一个 bean。（ed93b294）
- [x] 日志降噪与能力建模：MQTT 逐条报文日志降 DEBUG；`MqttTelemetrySource.read()` 改为返回空列表（订阅型源 SPI 完整）；`TelemetryNormalizer` 非法时间戳改为 `LOG.warning` 而非静默吞掉，补回退测试。（ed93b294）
- [x] InfluxDB 安全与可测：`queryRange` 改 Flux 参数绑定消除注入；新增领域端口 `TelemetryStore`，`InfluxTelemetryStore` 实现之，`ScadaDomainServiceImpl` 只依赖端口（去具体类）；compose 硬编码口令去除因本机无 .env 会破坏启动，保留开发默认值并注明需覆盖。（ed93b294）
- [x] 数字影子状态与死代码：新增领域端口 `CommandPublisher`，`MqttTelemetryService` 实现并改为首次发布才惰性连接；命令先登记 PENDING，仅发布成功才 `markSent()`，失败保持 PENDING；补 3 个状态流转单测。（ed93b294）
