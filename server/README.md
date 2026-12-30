# 后端 Server

此项目是zk+dubbo+grpc+protobuf+spring-cloud-gateway的micro-services

> **开发指引**：完整开发流程、代码规范、API 生成、测试等请参见 [DEVELOPMENT.md](../DEVELOPMENT.md)。

## Directory 目录结构

- - common 公共模块
- - gateway 网关中心
- - mall-domain/ 商城域
  - mall-catalog-service: 商品目录（product、mall-supplier、recommendation、review 合并）
  - mall-trade-service: 交易（order、payment、cart、promotion、after-sale 合并）
  - mall-user-service: 用户（user、user-action、risk-control 合并）
  - mall-social-service: 社交电商（live、group-buying、social-commerce 合并）
- - platform-domain/ 平台域
  - platform-service: 平台通用（message、media、commission、cs、data-analysis、tenant、developer-portal 合并）
- - factory-domain/ 工厂域
  - factory-service: 制造执行与数字影子可视化监控（mes、digital-twin、production 合并）
- - supply-chain-domain/ 供应链域
  - scm-inventory-service: 库存（inventory、warehouse、supplier、dom、inventory-alert 合并）
  - scm-logistics-service: 物流（logistics、procurement、rma 合并）
- - ai-domain/ AI 域
  - ai-service: AI 能力（forecasting、route-optimizer 合并）
- - erp-domain/ ERP 域
  - finance-service: 财务（finance、invoice、reporting、settlement 合并）
  - erp-management-service: 经营管理（crm、hrm、project 合并）
- - blockchain-domain/ 区块链域
  - blockchain-service: 链上能力（wallet、traceability 合并）
- - data-pipeline/ 数据管道（独立模块，不属于任何域）

本地多服务启动：`./run-server.sh`（服务列表见 `scripts/server-services-registry.sh`）。
仅启动商城域 + 网关：`./run-mall-server.sh --dev`。

**端口占用（Windows 特别注意）**：默认端口段 10081-10125 可能被系统保留。Windows 的
Hyper-V/WSL 主机网络服务会预订 100 个端口一段的 "excluded port range"，即使没有任何进程
监听，绑定这些端口也会失败（`Port 10081 was already in use` / WSAEACCES）。此时用端口偏移
把整栈挪到空闲端口段：

```bash
SERVER_PORT_OFFSET=1000 ./run-mall-server.sh --dev   # 网关落到 11081
SERVER_PORT_OFFSET=1000 ./run-server.sh               # 全量服务同样偏移
```

端口以 `scripts/server-services-registry.sh` 为准（`SERVER_PORT_OFFSET` 默认 0，即文档端口）。
网关与服务之间按 Zookeeper 服务名（`spring.application.name`）路由，与 HTTP 端口无关，
因此偏移不会影响服务发现。

Docker Compose 保持容器内 Gateway 端口固定为 `10081`，仅允许覆盖宿主机映射端口：
在根目录 `.env` 设置 `GATEWAY_HOST_PORT=11081` 即可使用 `11081:10081`。
`SERVER_PORT_OFFSET` 仅用于 `run-server.sh` / `run-mall-server.sh` 直接启动本机 Java 进程；
Compose 不对容器内服务端口做算术偏移，避免破坏服务间的固定端口与健康检查。

Docker / Compose 构建（上下文为**仓库根目录**）：

```bash
docker build -f server/Dockerfile --target mall-catalog-service .
docker compose -f docker-compose.yml -f docker-compose.server.yml up -d mall-catalog-service
```

**环境变量配置**（docker-compose.env.yml）：
所有服务配置使用 `${VAR:-默认值}` 格式的环境变量注入，具体说明：

- **PostgreSQL**: `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` - 数据库初始化凭据
- **Redis**: `REDIS_PASSWORD` - Redis 访问密码
- **ZooKeeper**: `ZOOKEEPER_CLIENT_PORT` - ZK 客户端端口
- **MongoDB**: `MONGO_INITDB_ROOT_USERNAME`, `MONGO_INITDB_ROOT_PASSWORD` - Mongo 初始管理员凭据
- **IPFS**: IPFS 节点连接配置
- **RocketMQ**: `NAMESRV_ADDR` - Name Server 地址，`SERVER_ADDR` - Broker 服务地址
- **Kafka**: `KAFKA_ADVERTISED_LISTENER` - Kafka 发布者监听地址

**关键服务环境变量模式**：
- `spring.cloud.zookeeper.discovery.prefer-ip-address: true` - 所有服务按 IP 注册而非 FQDN，避免 DNS 解析失败
- `spring.datasource.url` - 使用 `jdbc:postgresql://${POSTGRES_HOST:-localhost}:${POSTGRES_PORT:-5432}/${POSTGRES_DB}` 格式
- `payment.price-engine.mock-prices` - 价格引擎熔断降级开关，开启后返回模拟价格数据
- `clickhouse.url` - data-pipeline 使用 Docker 服务名 `jdbc:clickhouse://clickhouse:8123/meta_web_analytics`（非 localhost）

### 集成测试所需外部服务

部分集成测试依赖真实中间件，缺少对应服务时会**自动跳过**（不阻塞 CI）：

| 测试类 | 依赖服务 | 未启动时的行为 | 启动命令 |
|--------|----------|----------------|----------|
| `ErpMesIntegrationTest` (finance-service) | Kafka `localhost:9092` | 整个测试类跳过（`assumeTrue` 前置检查） | `docker compose -f docker-compose.env.yml up -d kafka` |
| `MesPostgresTest` (factory-service) | PostgreSQL | 逐个用例跳过 | `docker compose -f docker-compose.env.yml up -d postgres` |

Kafka topic 由 broker 自动创建（`KAFKA_AUTO_CREATE_TOPICS_ENABLE=true`），常用 topic：

- `mes.work_order_completed` - MES 工单完成事件（触发 ERP 成本核算）
- `mes.task_completed` - MES 任务完成事件
- `production.events` - 生产订单事件

**运行全量测试**：
```bash
cd server
mvn -o clean test          # 需要 PostgreSQL/Kafka 的用例在服务未启动时自动跳过
mvn -o -pl <module> -am test   # 单模块测试
```

端口分配（合后 14 个 Java 服务）：

| 端口 | 服务 | 域 |
|------|------|-----|
| 10081 | gateway | gateway |
| 10082 | mall-catalog-service | mall |
| 10083 | mall-user-service | mall |
| 10084 | mall-trade-service | mall |
| 10085 | platform-service | platform |
| 10095 | mall-social-service | mall |
| 10101 | factory-service | factory |
| 10103 | ai-service | ai |
| 10105 | scm-inventory-service | supply-chain |
| 10107 | scm-logistics-service | supply-chain |
| 10110 | finance-service | erp |
| 10114 | blockchain-service | blockchain |
| 10122 | data-pipeline | 数据管道（独立模块） |
| 10125 | erp-management-service | erp |

> 完整的 46 → 15 合并映射见 [docs/microservice-consolidation.md](../docs/microservice-consolidation.md)。

K8s 扩展服务：`kubectl apply -f k8s/services/extended-domain-services.yaml`

### 本地工厂单档部署（唯一口径）

本地跑「数字孪生 / 工厂」整栈时，以**根 `docker-compose.yml` 叠加
`docker-compose.digital-twin.yml`** 为唯一 compose 入口（根文件已 `include`
`docker-compose.env.yml` / `docker-compose.server.yml` / `docker-compose.ai.yml`）：

```bash
docker compose -f docker-compose.yml -f docker-compose.digital-twin.yml up -d
```

该叠加把 gateway / mall-user-service / factory-service 切到 `prod` profile，
并让 factory-service 只经网关对外、自身不发布端口。端口口径（宿主侧访问）：

| 端口 | 服务 | 发布范围 | 说明 |
|------|------|----------|------|
| 10081 | gateway | 宿主机 `ports` | **唯一对外 HTTP 入口**；所有前端 / 桌面端经此访问，URL 带 `/{serviceId}` 前缀 |
| 10101 | factory-service | 仅容器内 `expose` / healthcheck | 不对宿主机发布，经 Zookeeper 服务发现由网关路由；不要把 10101 当本地直连入口 |
| 9092 | kafka (`PLAINTEXT`) | host 网络监听 | 宿主机本地进程 / 测试用（`localhost:9092`） |
| 9094 | kafka (`PLAINTEXT_DOCKER`) | host 网络监听 | bridge 网络容器用，经 `host.docker.internal:9094`（可用 `KAFKA_BRIDGE_PORT` 覆盖） |
| 2181 / 5432 / 6379 | zookeeper / postgres / redis | 见 `docker-compose.env.yml` | 标准中间件端口；本机若有端口偏移写入 `.env`，不改 compose |

**Kafka 容器内解析**：broker 跑在 host 网络、无 `kafka` DNS 名，且用双 listener。
bridge 网络的服务（如 factory-service）必须通过
`SPRING_KAFKA_BOOTSTRAP_SERVERS=host.docker.internal:9094` 接入，并在 compose 里配
`extra_hosts: host.docker.internal:host-gateway`；broker 的 `PLAINTEXT_DOCKER`
listener 同样 advertise `host.docker.internal:9094`，避免客户端在 bootstrap 后被
重定向到自身的 `localhost:9092`。改 `KAFKA_BRIDGE_PORT` 时须同步改
`KAFKA_BOOTSTRAP_SERVERS`（两者默认值均含 9094）。二者的默认值与变量清单见根目录
`.env.example`；运行联调须另行获准。

**不属于本仓库的端口**（勿在本仓库 compose 中重复定义）：桌面端 Electron 应用已迁至
独立仓库 `lotaway/meta-note`，其 `5051`（渲染层内部 API，仅 `127.0.0.1`）、
`5050`、`WHISPER_URL` 与内置 `llama-server` 的 `8080` 由那边自行维护。graph-node
的 `8000`（`docker-compose.graph.base.yml`）属可选 Graph 栈，不在工厂单档 compose
叠加内。

## 微服务功能说明

### server - 父项目

主要负责引入所有基础依赖库

### common - 公共模块
**职责**: 跨服务共享的基础能力，也负责增强依赖库+公共配置
- 统一错误处理
- 通用工具类
- 常量定义
- 公共配置
- 分布式 ID 生成器

### gateway - API 网关
**职责**: 统一 API 入口，负责请求路由、负载均衡、限流、鉴权、日志
- 请求路由与转发
- JWT 令牌验证
- 接口限流与熔断
- 统一响应格式
- 请求日志记录

### mall-catalog-service - 商品目录服务（mall 域）
**职责**: 商品与类目核心（合并原 product、mall-supplier、recommendation、review 服务）
- 商品发布与编辑、商品类目管理、SKU/SPU 管理
- 商品搜索与过滤、商品评价与问答
- 供应商管理
- AI 辅助购物（文本纠错、智能匹配、以图搜图、一站式搜索，见下方专节）

### mall-trade-service - 交易服务（mall 域）
**职责**: 交易核心（合并原 order、payment、cart、promotion、after-sale 服务）
- 订单创建与状态管理（待支付、已支付、已发货、已完成、已取消）
- 订单取消与退款、订单 History、逆向流程（退货、退款）
- 购物车管理（加购、批量操作、数量修改、勾选结算、登录后合并）
- 支付通道集成（微信 / 支付宝 / Stripe）、支付回调与退款
- 营销活动（优惠券、满减、限时折扣、拼团、秒杀）与营销规则计算
- **注意**: 订单不直接操作库存，通过事件调用 scm-inventory-service
- **收货快照**：订单创建必须提供当前用户拥有的 `memberReceiveAddressId`（RPC `shippingAddressId`、GraphQL `shippingAddressId`）；服务端校验地址归属与收件人姓名/电话后，将姓名、电话、省市区、详细地址、邮编复制到订单，不依赖后续用户地址变更。
- **金额与配送快照**：`tb_order` 保存商品总额、运费、优惠券抵扣、积分抵扣、总折扣和实付金额；发货时保存物流公司、运单号和物流联系电话。
- **状态兼容**：`order_status` / `order_type_code` 是交易域规范字段；旧管理端 `status` / `order_type` 保留并同步，避免新旧订单入口状态不一致。

### mall-user-service - 用户服务（mall 域）
**职责**: 用户体系（合并原 user、user-action、risk-control 服务）
- 注册与登录（手机号、邮箱、第三方 OAuth）、用户信息 CRUD
- 用户地址管理、会员等级与积分、用户标签与画像
- 用户行为采集与分析（浏览记录、收藏、足迹、搜索历史）
- 风险控制

### mall-social-service - 社交电商服务（mall 域）
**职责**: 社交电商互动（合并原 live、group-buying、social-commerce 服务）
- 直播、拼团、社交电商等互动能力（REST 控制器 + admin 接口，无 GraphQL 子图）

### data-pipeline - 数据管道服务
**职责**: ETL 数据处理与 OLAP 分析，负责消费事件、写入 ClickHouse
- 消费 Kafka/RocketMQ 事件（订单、库存、用户行为）
- 数据转换与清洗（维度字段补充）
- 写入 ClickHouse 分析表
- OLAP 多维查询接口
- 数据血缘追踪（lineage）
- WebSocket 实时看板推送
- **注意**: 该模块为独立服务，不继承 common 模块的默认配置；依赖 ClickHouse 作为分析数据库

### platform-service - 平台服务（platform 域）
**职责**: 平台通用能力（合并原 message、media、commission、cs、data-analysis、tenant、developer-portal 服务）
- 消息通知（站内信、短信、邮件、模板与渠道配置）
- 文件与媒体管理（图片处理、视频转码、OSS 对象存储、CDN）
- 分销与佣金（计算规则、结算、分销关系、提现）
- 客服会话（含 WebSocket）、数据分析、租户管理、开发者门户

### scm-inventory-service - 库存服务（supply-chain 域）
**职责**: 库存与仓储（合并原 inventory、warehouse、supplier、dom、inventory-alert 服务）


DOM 仓库选址使用标准坐标与道路路线接口：仓库和收货地址可保存 WGS84 latitude/longitude；缺少坐标时通过可配置的 Nominatim-compatible geocoding API 解析地址，再通过 OSRM-compatible driving route API 获取道路距离。配置项为 `dom.routing.geocoding-url`、`dom.routing.routing-url` 和 `dom.routing.user-agent`，默认使用公开兼容端点，生产环境可替换为自托管或商业兼容服务。运费按 `dom.sourcing.shipping-cost-per-km` 与 `dom.sourcing.handling-cost-flat` 计算；未能解析坐标或获取路线时跳过该仓库，不使用直线距离或估算值。

库存预警通知使用统一 `NotificationSender`：EMAIL 通过 platform MessageService 的 SMTP/STARTTLS 发送，SMS 通过 `notification.sms.endpoint` POST JSON `{to,message}`，可配置 Authorization header/scheme/token；HTTP 2xx 且响应未显式返回 `success:false` 视为已接收。通知收件人为 userId，由 UserService RPC 获取邮箱/手机号，业务 listener 不保存或拼装供应商字段。环境变量为 `NOTIFICATION_SMS_ENDPOINT`、`NOTIFICATION_SMS_AUTHORIZATION_HEADER`、`NOTIFICATION_SMS_AUTHORIZATION_SCHEME`、`NOTIFICATION_SMS_API_TOKEN`。
### scm-logistics-service - 物流服务（supply-chain 域）
**职责**: 物流与采购（合并原 logistics、procurement、rma 服务）

### finance-service - 财务服务（erp 域）
**职责**: 财务与结算（合并原 finance、invoice、reporting、settlement 服务）

### erp-management-service - 经营管理服务（erp 域）
**职责**: 企业经营管理（合并原 crm、hrm、project 服务）
- 客户关系管理（线索池、商机、客户联系人、工单、营销活动、看板）
- 人力资源（HRM）
- 项目管理（控制器 base path 为 `/project-service/*`）

### factory-service - 工厂服务（factory 域）
**职责**: 制造执行与数字影子可视化监控（合并原 mes、digital-twin、production 服务）

#### 数字影子边界（单向，不写回）
本仓库的数字孪生能力定位为**数字影子（digital shadow）/ 可视化监控**：现场数据单向流入展示层，系统不自动向产线写回、不形成闭环控制。

- **数据流**：现场来源（MQTT / 后续 PLC/OPC UA 适配器）→ `TelemetrySource` → `ScadaDomainService` → 关系库 / InfluxDB → WebSocket / REST → 前端展示；数字孪生 `Device` 的注册、状态、心跳和位置更新另经 `DeviceStateSyncPort` 单向同步到已绑定的 MES `Equipment` 影子记录。MES 设备状态同步不向数字孪生设备或现场下发控制命令。
- **MQTT 遥测消息**：topic 使用 `mes/equipment/{equipmentCode}/telemetry`；payload 必须包含 `timestamp`（Unix 毫秒或 ISO-8601）或设备生成的稳定 `eventId`。建议同时提供两者。设备重发同一消息时必须复用原 `eventId`，不得用同一 ID 表示不同内容；未提供 eventId 时，服务按 topic、设备、timestamp 和 point 内容生成稳定 ID。
- **幂等写入**：每个 metric point 独立生成 eventId，关系库通过部分唯一索引去重；重复事件复用原始 SQL 记录和采集时间，再次写入 InfluxDB。没有 timestamp 和 eventId 的消息会进入遥测失败记录，不会被当作有效数据写入。
- **失败遥测处理**：管理员可通过 `POST /api/mes/scada/telemetry/failures/{id}/replay` 重放 OPEN 失败记录；重放成功后自动标记 RESOLVED。重放复用 eventId，SQL/Influx 写入具备幂等性；失败时记录保持 OPEN，可修复设备映射或依赖后再次重放。
- **失败队列与 ACK 语义**：`mes_scada_telemetry_failure` 是应用级持久失败队列，不使用独立 broker DLT。失败阶段分别记录为 `NORMALIZATION`、`NO_CONSUMER`、`INGESTION`；MQTT QoS 1 仅在正常处理成功或失败记录持久化成功后 ACK。失败记录本身无法写入时不 ACK，由 broker 按持久会话重新投递。
- **自动重试**：MQTT 下游写入仅对数据库/网络类瞬时异常进行有界指数退避重试，默认最多 3 次，间隔从 250ms 增长至 2s；数据校验、事件 ID 冲突等非瞬时错误不重试，最终失败会持久化为 OPEN 记录。
- **MQTT 持久会话**：数字孪生 Compose overlay 在启用 MQTT 时默认关闭 clean session，使用固定 client ID，并将 Paho 文件持久化目录放在 `factory_service_data` 命名卷中；Mosquitto broker 数据位于 `mqtt_data` 命名卷。每个 broker 上的消费实例必须使用唯一 client ID，多副本不得共用同一 ID。
- **命令端点**：`POST /api/mes/scada/commands` 仅登记人工触发的设备命令；启用 MQTT 后，服务向 `mes/equipment/{equipmentCode}/command` 发布 protocolVersion=1 envelope，包含稳定 `commandCode`、设备编码、命令类型、业务 payload 和创建时间；只有收到 broker QoS 1 PUBACK 后才标记 SENT。服务监听 `mes/equipment/{equipmentCode}/command/ack`，按 `commandCode + equipmentCode` 接收 `EXECUTED`/`FAILED` 结果，重复相同 ACK 不重复变更状态，冲突 ACK 拒绝覆盖终态。

命令 envelope 示例：

```json
{
  "protocolVersion": 1,
  "commandCode": "CMD-...",
  "equipmentCode": "AGV-001",
  "commandType": "START",
  "payload": "{}",
  "createdAt": "2026-12-27T12:00:00"
}
```

- **设备端幂等协议要求**：设备使用稳定且唯一的 MQTT client ID、`cleanSession=false`，以 QoS 1 订阅自身的 `/command` topic；设备必须先将 `commandCode` 写入持久化命令日志，再执行物理动作；相同 commandCode 再次到达时不得重复执行，已完成命令应重发已持久化的同一 ACK。设备应先持久化终态结果，再以 QoS 1 发布 ACK。设备断电后若无法确认物理动作是否已发生，必须进入人工/状态对账流程，不得盲目重执行。broker ACL 应限制设备只能发布自身 ACK topic。此协议不宣称跨物理设备故障的 exactly-once。命令自动重试仍保持关闭，直到设备固件实现并通过该协议验收。

- **通用边缘设备参考适配器**：`EdgeMqttCommandExecutionAdapter` 使用标准 MQTT 3.x QoS 1、protocolVersion=1 envelope 和 ACK topic；设备厂商只需提供 `CommandExecutor` 实现，不需要修改中心服务协议。`FileCommandExecutionJournal` 以 append-only JSONL + fsync 持久化 commandCode、payload fingerprint 和执行状态；相同命令重放原 ACK，commandCode 携带不同 payload 会拒绝，重启后遗留 IN_PROGRESS 命令返回 FAILED/unknown 而不再次执行。该策略保证适配器不重复发起已登记命令，但物理动作与日志无法跨设备断电实现事务 exactly-once；设备驱动仍应将 commandCode 传入设备自身支持的幂等操作。每台设备必须使用独立 clientId 和持久化目录；适配器支持 MQTT username/password，TLS 由 `ssl://` broker URI 启用，设备账号通过 broker ACL 限制到自身 command/ACK topic。
命令 ACK payload 示例：

```json
{
  "protocolVersion": 1,
  "commandCode": "CMD-...",
  "equipmentCode": "AGV-001",
  "status": "EXECUTED",
  "resultMessage": "target position reached"
}
```

生产 MQTT broker 应通过 ACL 限制设备只能发布自身的 `/command/ack` topic，服务端才可发布 `/command` 并订阅 ACK topic。
- **演示数据**：仅 `demo` profile 下的一次性初始化，带 `source=DEMO` 标识；prod 不注入演示数据、模拟器也不在 prod 改写运行时状态。前端以标签区分 REAL / DEMO。
- **命名**：产品与文档统一使用「数字影子 / 可视化监控」；`digital-twin` 仅作为代码包与 compose 文件名保留（兼容性），不代表闭环数字孪生。

### ai-service - AI 服务（ai 域）
**职责**: AI 能力服务（合并原 forecasting、route-optimizer 服务）

### blockchain-service - 区块链服务（blockchain 域）
**职责**: 链上能力（合并原 wallet、traceability 服务）




## 多租户请求上下文

Gateway 仅接受 JWT 中经过验证的 tenantId，或由请求 Host 命中显式配置的可信域名映射。外部传入的 `X-Tenant-Id` 始终先被剥离，不能由客户端自行指定。匿名请求可通过以下配置绑定到租户：

```yaml
gateway:
  tenant:
    domains:
      shop.example.com: 10001
      another-shop.example.com: 10002
```

域名映射必须由部署方按真实租户域名和数据库 tenant ID 配置，不提供虚构默认值。已认证 JWT 的 tenantId 与 Host 映射不一致时 Gateway 返回 403；JWT 未携带 tenantId 时可使用已匹配的可信 Host 映射。匿名请求未命中映射时不注入 tenantId，tenant-scoped 数据访问继续 fail-closed，不会退化为跨租户公共查询。

入口反向代理必须校验 TLS SNI/Host 与实际绑定域名，拒绝未知域名和伪造 Host；服务端口不得直接对公网开放。该映射是静态部署配置，租户域名变更后需要同步更新 Gateway 配置。

## 前端接入网关约定

所有前端（C 端 `apps/client/`、后台 `apps/backstage-admin/`）**统一通过 API 网关 `gateway`（端口 10081）访问后端微服务**，无需了解具体是哪个后端服务负责哪个接口。

客服 WebSocket 同样统一经过 Gateway：
- 客户端会话：`/platform-service/ws/cs/{sessionId}`
- 后台坐席：`/platform-service/ws/cs/agent-{agentId}`
- WebSocket upgrade 使用短期 JWT query token；Gateway 验证后移除 query token，并注入 HMAC internal token 与可信 userId/userRole。platform-service 的 Spring WebSocket handshake interceptor 再验证 internal token，连接建立后按 customerId/adminId 校验会话和坐席归属。
- 不允许绕过 Gateway 直接访问平台服务 WebSocket；agent 路径仅 ADMIN/MANAGER 可访问，客户会话路径仅 ADMIN/MANAGER/USER 可访问。


### 路由机制

后端 gateway 开启了 Spring Cloud Gateway 的 **Discovery Locator**（`spring.cloud.gateway.discovery.locator.enabled: true`），结合 Zookeeper 服务发现，实现全自动服务分流：

1. 前端请求只需指向网关地址 `http://<gateway-host>:10081`
2. 请求 URL 带上服务名前缀，格式为 `/<service-name>/...`，例如 `/mall-catalog-service/products`、`/mall-trade-service/order/list`
3. Gateway 根据服务名前缀从 Zookeeper 发现对应服务实例，自动 strip 掉前缀后转发至目标微服务
4. 所有服务按 IP 注册（`spring.cloud.zookeeper.discovery.prefer-ip-address: true`），避免 DNS 解析失败

### 前端实现方式

- **C 端（`apps/client/`）**：手写 API 直接在 URL 中携带服务名前缀，如 `/mall-catalog-service/products`，再拼接网关 baseUrl（端口 10081）。
- **后台（`apps/backstage-admin/`）**：通过 `src/utils/http.ts` 的 `SERVICE_PREFIX_MAP` 在请求拦截器中自动为 URL 添加服务名前缀，例如 `/product/list` → `/mall-catalog-service/product/list`，再经 gateway 自动分流。

### 前端无需关心

前端不需要知道：
- 具体的后端服务实例 IP 和端口
- 哪个微服务域（mall / platform / factory / erp 等）负责该接口
- 服务是否有多个实例进行负载均衡

前端只需关心：
- 网关入口地址（`VITE_BASE_SERVER_URL` / `EXPO_PUBLIC_BACK_API_HOST`，端口 10081）
- 接口路径中带上正确的服务名前缀

---

## 服务间调用原则

后端调用只允许以下两种方式，不得跨越界限：

1. **外部 / 客户端 → 后端**：统一经网关 `gateway`（10081）按服务名前缀分流，受 JWT 约束；服务自身不直接对公网暴露端口（compose 中除 gateway 外一律只写 `expose`）。
2. **服务 → 服务**：用 `@DubboReference(check = false, lazy = true)` 通过 Zookeeper 发现并调用，视作程序内部访问，只传必要的用户 id 等上下文，不经网关、不受 JWT 约束。治理端点（含 `/governance/**` 的写操作）同理，服务之间走治理 RPC，不作为绕过网关的 HTTP 后门。

禁止项：
- 禁止 `@FeignClient`。
- 禁止服务之间写死 service url 或 HttpClient 的 ip:port（含 `localhost:808x` 之类默认值）。
- 禁止客户端直连非网关的服务端口。

外部系统（区块链 RPC / 支付 / 钉钉 webhook / LLM provider / MinIO / Milvus 等）不属于服务间调用，按其原生协议（多为 HTTP）接入，不受本原则限制。

### 协议强制 HTTP 的豁免（2026-11-17 决策）

以下两类调用因协议本身要求 HTTP，Dubbo 无法替代，明确豁免，保持现有 HTTP 方式：

- **GraphQL Federation 子图调用**：`gateway/.../graphql/FederationRouter.java` 中 gateway 到各服务 `/graphql` 子图的查询。GraphQL Federation 的 `_entities` / `_service` 协议与 `application/graphql-response+json` 语义绑定 HTTP，子图必须以 HTTP 端点暴露。
- **OpenAPI 文档聚合**：`gateway/.../config/OpenApiConfig.java` 中 gateway 拉取各服务 `/v3/api-docs` 的 spec。OpenAPI 规范文档本身是 HTTP 资源，聚合器按 HTTP GET 获取。

豁免仅限上述协议性读取，不得借此新增服务间的业务数据 HTTP 直连；业务调用仍须走 Dubbo。

---

## AI 辅助购物（mall-catalog-service）

AI 辅助购物能力已随 `recommendation-service` 并入 `mall-catalog-service`（端口 10082）：**文本纠错**、**智能匹配**、**以图搜图**、一站式搜索。

- **路由**：所有 REST 请求以 gateway 为入口、配合 ZK 服务发现（discovery locator）转发，URL 需带服务名前缀 `/mall-catalog-service/...`；C 端和后台的前端代码已按此约定接入（后台 `http` 工具通过 `SERVICE_PREFIX_MAP` 自动添加前缀）。
- **AI Provider**：OpenAI 兼容协议（`/v1/embeddings`、`/v1/images/embeddings`、`/v1/chat/completions`），`base-url/api-key/model` 在 `application.yml` 的 `ai-shopping.*` 下配置，可被 `ai_shopping_config` 表（DB）覆盖，后台页面可维护。
- **向量库**：Milvus（REST API）；`vector.store=memory` 时用内存向量库兜底（默认）。
- **Milvus 网络**：`docker-compose.ai.yml` 已纳入主 compose `include`，etcd/minio/milvus 统一挂载到 `meta-web-three` 网络，与后端服务同网互访（`milvus:19530`）。

## 添加新服务清单

添加一个新微服务时，需按以下清单逐项完成，否则会导致构建或运行失败：

1. `protos/` 下新建 `.proto` 文件定义服务接口和消息结构
2. 在项目根目录执行 `make gen`，借助 `Makefile` 生成 Java 胶水代码到 `common` 模块
3. 在 `server/<domain>/<service>/` 下新建 Spring Boot 项目，实现 `common` 中的接口；**`application.yml` 必须参照 `server/_templates/application-service.yml` 模板编写**
4. 调用方通过以下方式引用该服务：
   - Java 服务：调用方使用 `@DubboReference(check = false, lazy = true)` 注入服务并调用服务接口方法
   - 非 Java 服务：通过 ZK + gRPC 方式，结合生成的 proto 代码进行调用
5. 在 `scripts/server-services-registry.sh` 中按 `服务名|模块路径(相对server/)|HTTP端口` 格式追加一行注册服务
6. 若新服务暴露 GraphQL 端点（`/graphql`），在 `gateway/.../graphql/FederationRouter.java` 中的以下四处注册：
   - `SUBGRAPH_URLS`：添加 `服务名 → http://<service-name>/graphql` 映射
   - `ROOT_FIELD_OWNER`：添加该服务暴露的所有根查询/变更字段
   - `ENTITY_TYPES`：添加该服务定义的 Federation entity 类型
   - `buildCombinedSdl()`：添加该服务的 GraphQL 类型定义
7. 在 `server/Dockerfile` 中新增 `FROM eclipse-temurin:17-jre-jammy AS <service-name>` 构建阶段
8. 在 `docker-compose.server.yml` 中新增 service 定义（参考已有服务模板 `<<: *java-service`），含 `hostname`、`expose`、`volumes` 等；除 gateway 外一律只写 `expose`，不要写 `ports` 宿主映射，统一经网关访问
9. 对照下方端口表分配未占用的端口（10101+ 为新增领域服务）
10. 不需要在 `allow-ports-firework.sh` 放行该服务端口：除 gateway `10081` 外，Java 服务只在 compose 网络内暴露，外部统一经网关访问
11. **K8s 配置最简补齐**：为该服务添加 Kubernetes 部署/访问 yaml（放在 `k8s/services/`），并在需要的话加入 `k8s/services/extended-domain-services.yaml` 以纳入一键部署；最终以 `k8s/deploy-all.yaml` 为入口完成落地。

说明：
- `run-server.sh` 会自动读取 `scripts/server-services-registry.sh` 中的服务列表，无需手动修改
- 服务的 `spring.application.name` 必须与 `SUBGRAPH_URLS` 中的服务名一致，才能被 `@LoadBalanced RestTemplate` 通过 Zookeeper 服务发现正确路由
- GraphQL Federation 子图由 `FederationRouter` 通过 HTTP 转发，新增子图只需按第 6 步注册 URL、根字段、实体类型和 SDL；不要为子图数据访问额外添加 gateway Dubbo Client。只有独立的内部 RPC 用途（如 ApiKeyAuthFilter）才需要网关 Dubbo 引用

## 微服务必填配置清单

以下配置项在各微服务的 `application.yml`（或 profile 文件）中**无有效默认值**（占位符 `your_*` / 空值），启动服务前必须替换为真实值，否则对应功能将运行失败。

| 微服务 | 配置项 | 当前值 | 说明 |
|--------|--------|--------|------|
| mall-trade-service | `payment.fiat.alipay.app-id` | `your_alipay_app_id` |  支付宝 AppID，占位符 |
| mall-trade-service | `payment.fiat.alipay.private-key` | `your_alipay_private_key` | 支付宝应用私钥（RSA2），占位符 |
| mall-trade-service | `payment.fiat.alipay.public-key` | `your_alipay_public_key` | 支付宝公钥，占位符 |
| mall-trade-service | `payment.fiat.wechat.enabled` | `false` | 微信支付默认关闭，需显式启用 |
| mall-trade-service | `payment.fiat.wechat.app-id` | 空字符串 | 微信移动应用 AppID，与客户端 `EXPO_PUBLIC_WECHAT_APP_ID` 保持一致 |
| mall-trade-service | `payment.fiat.wechat.mch-id` | 空字符串 | 微信支付商户号 |
| mall-trade-service | `payment.fiat.wechat.private-key-path` | `/run/secrets/wechatpay/apiclient_key.pem` | 商户 API 私钥文件 |
| mall-trade-service | `payment.fiat.wechat.merchant-serial-number` | 空字符串 | 商户 API 证书序列号 |
| mall-trade-service | `payment.fiat.wechat.api-v3-key` | 空字符串 | 32 字节 APIv3 密钥 |
| mall-trade-service | `payment.fiat.wechat.public-key-path` / `public-key-id` | 空字符串 | 可选；使用微信支付公钥模式时必须同时配置 |
| mall-trade-service | `payment.fiat.wechat.notify-url` | 空字符串 | Gateway HTTPS 支付通知地址 |
| mall-trade-service | `payment.crypto.wallet.api.key` | `your_api_key` | 区块链钱包 API Key，占位符 |
| mall-trade-service | `payment.crypto.wallet.hot-wallet.*` | `your_*_hot_wallet_address` | 热钱包地址（BTC/ETH/USDT），占位符 |
| mall-trade-service | `payment.crypto.wallet.cold-wallet.*` | `your_*_cold_wallet_address` | 冷钱包地址（BTC/ETH/USDT），占位符 |
| mall-trade-service | `payment.reconciliation.payment-platform-api-url` | 空字符串 | 对账平台 API 地址为空；若启用对账功能需配置 |
| mall-trade-service | `payment.reconciliation.notification-recipient-ids` | 空字符串 | 对账 IN_APP 通知接收人用户 ID，逗号分隔（环境变量 `RECONCILIATION_NOTIFICATION_RECIPIENT_IDS`）；配置后通过 platform MessageService Dubbo RPC 发送 |
| mall-trade-service | `payment.reconciliation.dingtalk-webhook-url` | 空字符串 | 钉钉告警 Webhook 为空；若启用对账告警需配置 |
| blockchain-service | `blockchain.evm.rpc-url` | `https://mainnet.infura.io/v3/YOUR_PROJECT_ID` | Infura Project ID `YOUR_PROJECT_ID` 为占位符 |
| mall-user-service | `x.apikey` / `x.secretkey` | 空字符串 | 环境变量 `TWITTER_API_KEY` / `TWITTER_API_SECRET`；未配置时 `/user/checkOAuth1` 返回 503 |
| mall-catalog-service | `ai-shopping.embedding.base-url` / `api-key` / `model` | 空字符串 | AI 智能匹配文本向量化端点；未配置则智能匹配不可用 |
| mall-catalog-service | `ai-shopping.image-embedding.base-url` / `api-key` / `model` | 空字符串 | AI 以图搜图图像向量化端点；未配置则以图搜图不可用 |
| mall-catalog-service | `ai-shopping.llm.base-url` / `api-key` / `model` | 空字符串 | 文本纠错 LLM 端点；未配置时自动降级为本地词典纠错 |
| data-pipeline | `clickhouse.url` | `jdbc:clickhouse://localhost:8123/meta_web_analytics` | ClickHouse JDBC 连接 URL；Docker 内需改为 `jdbc:clickhouse://clickhouse:8123/meta_web_analytics` |

### 其他注意事项

- 所有微服务统一使用 **PostgreSQL**作为关系型数据库，禁止使用 MySQL。common 模块已配置 PostgreSQL 驱动和默认连接，各服务无需重复声明 datasource（除非需要多数据源）。
- **data-pipeline**：已依赖 common 模块，继承公共配置（datasource、Redis、Dubbo 等）；Kafka、RocketMQ 消费者组、ClickHouse 连接信息在 `application.yml` 默认 profile 中配置。
- **ClickHouse**：作为 data-pipeline 的分析数据库，已纳入 `docker-compose.env.yml`；启动前 `.env` 中 `CLICKHOUSE_HOST` / `CLICKHOUSE_PORT` / `CLICKHOUSE_USER` / `CLICKHOUSE_PASSWORD` 可留空使用默认值。

## AWS S3 Configuration

To use AWS S3, you need to configure the following properties in `.aws/credentials` file in the root directory of your project:

```bash
[default]
aws_access_key_id=s3_access_key
aws_secret_access_key=s3_secret_key
```

## Quartz Schedule Config

[Quartz SQL Scripts and Example](https://www.quartz-scheduler.org/downloads)

## Database Schema

每个微服务的初始化表结构定义在 `src/main/resources/db/schema.sql`。已有数据库不要重复执行初始化脚本；本次 MES 补齐另提供手动增量脚本，部署方式见下方章节，未引入自动迁移框架。

### 服务目录结构

```
<domain>/<service>/
├── src/main/resources/db/
│     └── schema.sql      -- 表结构定义（初始化脚本）
```

### ID 生成策略

多微服务环境下，统一使用代码生成 ID（雪花算法），避免数据库自增冲突：

- **IdType.ASSIGN_ID**: 使用 MyBatis-Plus 雪花算法生成 ID
- **IdType.INPUT**: 手动设置 ID（如订单号等业务主键）

禁止使用 `IdType.AUTO`（数据库自增）。

## MES 持久化与安全拆单（factory-service）

安灯类型、等级、事件，设备类型、状态配置、转换规则及拆单规则已接入 PostgreSQL / MyBatis-Plus；这些是 MES 常见业务能力，不代表 ISA-95 强制规定对应仓储接口。生产注入使用持久化仓储，不以内存实现作为完成标准。

### 数据库部署

先备份目标数据库，并在与目标环境结构一致的测试库验证。于仓库根目录执行以下命令（连接信息使用本地 PostgreSQL 环境变量或受保护的凭据配置，不将密码提交到仓库）：

```bash
psql -v ON_ERROR_STOP=1 -f server/factory-domain/factory-service/src/main/resources/db/migration/V20261015__mes_configuration_and_safe_split.sql
```

脚本使用事务、`CREATE TABLE IF NOT EXISTS` 和增量索引，不删除或覆盖已有工单、设备表。它不是任意旧结构的自动修复器：已有表必须具备脚本所用字段；新增非空/唯一约束要求存量数据不存在空值或重复。若失败，应先核对结构、清理不合规数据，再重试，不要忽略错误。应用连接与迁移连接必须指向相同数据库和 schema。

### 后端入口与边界

以下为 factory-service 的直接接口路径；经过网关时按项目约定添加 `/factory-service` 前缀。

| 能力 | 入口 |
|------|------|
| 安灯配置与事件 | `/api/mes/andon/types`、`/levels`、`/events`；事件支持 acknowledge、handle、resolve、close、escalate 操作 |
| 设备配置 | `/api/mes/equipment-types`；类型下的 statuses、transitions、status-machine 与 active 配置 |
| 设备手动转换 | `POST /api/mes/equipment/{id}/transition`，请求体为 `{"targetStatus":"目标状态编码"}` |
| 拆单规则 | `POST/GET /api/mes/work-order-splits/rules` |
| 拆单与子单查询 | `POST /api/mes/work-orders/{id}/split`、`POST /api/mes/work-order-splits/{parentId}`、`GET /api/mes/work-orders/parent/{parentId}` |
| 子单合并 | `POST /api/mes/work-orders/{id}/merge` |
| 物料需求查询与状态 | `GET /api/mes/material-requirements/{id}`、`GET /api/mes/material-requirements/work-order/{workOrderNo}`、`POST /api/mes/material-requirements/{id}/confirm`、`POST /api/mes/material-requirements/{id}/cancel`、`POST /api/mes/material-requirements/{id}/items/{itemId}/issue`、`POST /api/mes/material-requirements/{id}/items/{itemId}/cancel-issue`、`POST /api/mes/material-requirements/{id}/items/{itemId}/scrap` |

拆单支持 `BY_QUANTITY`、`MANUAL`、`BY_PROCESS` 和 `BY_BOM`，仅允许已保存的草稿工单。数量拆分按规则中的 splitQuantity 生成子单，手动拆分要求各子单为正整数且总量等于父单数量；工序拆分按生效的 ACTIVE 工艺路线为每个工序生成子单，并保存工序与路线版本快照；BOM 拆分按工单计划开始时间解析唯一有效的 ACTIVE MAIN BOM，SUBASSEMBLY 递归生成子工单并按子总成产品编码解析唯一有效 ACTIVE 工艺路线，MATERIAL/COMPONENT 生成所属工单的物料需求。BOM 单位直接作为领料单位，不执行隐式换算；物料需求数量使用 BigDecimal/NUMERIC，子工单数量必须为正整数。拆分在事务中执行父单行锁、规则条件和 BOM 层级校验、子单及物料需求持久化、BOM 版本快照写入和父单取消，父单转为 `CANCELLED` 防止重复拆分。

合并要求所有子单均为 `COMPLETED`；数量/手动拆分按子单 completedQuantity 求和，工序拆分按各工序完成量最小值聚合，并校验工序唯一性及路线版本快照。重复合并由父单状态和行锁保护。物料需求支持按 ID/工单号查询、确认、取消、领料、退料/冲销和实际报废登记；所有写操作锁定需求主单，报废不得超过已领数量，退料不得冲销已报废数量。

设备转换首先校验类型有效性；已绑定通用状态机时以该状态机为规则来源，未绑定时使用设备类型专属状态配置和转换规则，两者不叠加。未实现执行器的条件表达式、事件动作及自动/超时转换不能被手动入口绕过。本次未新增前端页面，也未完成目标环境部署和网关端到端验收。

### 验证

```bash
mvn -f server/factory-domain/factory-service/pom.xml test -DskipTests=false
```

真实 PostgreSQL 测试需设置 `MES_TEST_URL`（不含查询参数的 JDBC URL）、`MES_TEST_USER`、`MES_TEST_PASSWORD`，账号需有创建 schema 权限。每次运行创建并保留独立 `mes_verify_*` schema，不使用业务表；未设置 URL 时数据库测试会跳过。已验证 7 项拆单测试及 8 项 PostgreSQL/接口测试，包括迁移重复应用、持久化重载、安灯生命周期、设备规则、数量守恒、拒绝路径、事务回滚与并发防重复。这不等同于完整 Spring Boot 服务启动或生产验收。

## 支付模块配置

### 支付方式

| 支付方式 | SDK | 配置文件 |
|---------|-----|---------|
| 微信支付 | wechatpay-java:0.2.17 | mall-trade-service/src/main/resources/application.yml |
| 支付宝 | alipay-sdk-java | mall-trade-service/src/main/resources/application.yml |
| Stripe | stripe-java | mall-trade-service/src/main/resources/application.yml |

### 微信支付 App Pay

服务端使用微信支付 API v3 App 下单接口生成原生 SDK 参数。wechatpay-java 负责请求签名、应答验签和支付通知验签/解密。

配置项：

| 配置 | 环境变量 | 说明 |
|------|----------|------|
| payment.fiat.wechat.enabled | WECHAT_PAY_ENABLED | 显式启用，默认 false |
| app-id | WECHAT_PAY_APP_ID | 微信开放平台移动应用 AppID |
| mch-id | WECHAT_PAY_MCH_ID | 微信支付商户号 |
| private-key-path | Compose 固定为 /run/secrets/wechatpay/apiclient_key.pem | 商户 API 私钥 PEM 文件 |
| merchant-serial-number | WECHAT_PAY_MERCHANT_SERIAL_NUMBER | 商户 API 证书序列号 |
| api-v3-key | WECHAT_PAY_API_V3_KEY | 32 字节 APIv3 密钥 |
| public-key-path | WECHAT_PAY_PUBLIC_KEY_PATH | 可选，微信支付公钥 PEM 容器内绝对路径 |
| public-key-id | WECHAT_PAY_PUBLIC_KEY_ID | 可选，与公钥文件配套的公钥 ID |
| notify-url | WECHAT_PAY_NOTIFY_URL | 对外 HTTPS 回调地址 |

在仓库根目录创建 secrets/wechatpay/apiclient_key.pem，放入商户 API 私钥。该目录已加入 .gitignore，禁止提交证书或密钥。Docker Compose 以只读方式挂载到 /run/secrets/wechatpay。本地直接运行服务时，WECHAT_PAY_PRIVATE_KEY_PATH 必须指向绝对路径。

WECHAT_PAY_NOTIFY_URL 应设置为 Gateway 地址，例如：

https://your-domain.com/mall-trade-service/pay/wechat/callback

WECHAT_PAY_ENABLED 默认关闭。只有 AppID、商户号、私钥文件、证书序列号、32 字节 APIv3 密钥和 HTTPS 通知地址全部配置后，服务才会创建支付请求。默认使用自动平台证书模式，SDK 首次初始化会在线获取平台证书；如果商户使用微信支付公钥模式，则同时配置 WECHAT_PAY_PUBLIC_KEY_PATH 和 WECHAT_PAY_PUBLIC_KEY_ID，公钥文件放在 secrets/wechatpay 并通过容器内绝对路径传入。公钥路径与公钥 ID 必须同时配置。

### 支付宝与 Stripe

支付宝使用 ALIPAY_APP_ID、ALIPAY_PRIVATE_KEY、ALIPAY_PUBLIC_KEY 和 ALIPAY_NOTIFY_URL。Stripe 使用 STRIPE_SECRET_KEY、STRIPE_RETURN_URL 和 STRIPE_CURRENCY。

### 接口列表

| 接口 | 路径 | 说明 |
|------|------|------|
| 微信支付参数 | POST /mall-trade-service/pay/wechat/params | 创建 App Pay 预支付订单并返回原生调起参数 |
| 支付宝参数 | POST /mall-trade-service/pay/alipay/params | 返回支付宝 orderString |
| Stripe 参数 | POST /mall-trade-service/pay/stripe/params | 返回 Stripe clientSecret |
| 支付验证 | POST /mall-trade-service/pay/verify | 根据 paymentMethod 分别查询微信订单、支付宝交易或 Stripe PaymentIntent |

### 回调配置

支付回调必须通过 Gateway 的服务发现路由访问，不能直接请求服务端口：

| 支付方式 | 回调地址 |
|---------|---------|
| 微信支付 | https://your-domain.com/mall-trade-service/pay/wechat/callback |
| 支付宝 | https://your-domain.com/mall-trade-service/pay/alipay/callback |
| 兑换支付 | https://your-domain.com/mall-trade-service/exchange/payment/callback |

微信回调保留原始请求体，由 SDK 验签并解密，再校验 AppID、商户号、商户订单号、币种和金额；订单确认成功后才记录通知幂等键。客户端回调不是支付入账凭据，客户端还会通过服务端订单号查询微信交易状态。
