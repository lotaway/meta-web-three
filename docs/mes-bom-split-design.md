# MES BY_BOM 拆单设计

状态：第一阶段业务契约和开发实现已完成；编译、迁移与流程回归验证尚未执行。SUBASSEMBLY 生成子工单，MATERIAL/COMPONENT 生成物料需求；BOM 单位作为需求/领料单位，不执行隐式换算。

## 当前实现边界

- `WorkOrderSplitRule` 规则创建 API 已暴露并校验 `bomId`，仅接受有效 ACTIVE MAIN BOM。
- `BomBillOfMaterials` 已有产品编码、版本、版本状态、BOM 类型、生效时间和失效时间。
- `BomItem` 已有物料编码、单位编码、数量、损耗率、层级、父级物料编码及 `MATERIAL/COMPONENT/SUBASSEMBLY` 类型。
- `MaterialRequirement` 与明细仓储已接入 BY_BOM；独立命令服务支持查询/确认/取消/领料/退料/实际报废登记，所有写操作通过主表行锁串行化。
- 工厂域及供应链域没有通用物料基本单位/单位换算主数据。替代料的 `conversionRate` 是替代关系换算，不应当被当作通用单位换算。
- 物料需求领域状态与 Proto 状态枚举仍不一致：领域模型有 `DRAFT/CONFIRMED/ISSUED/PARTIALLY_ISSUED/COMPLETED/CANCELLED`，Proto 有 `PENDING/PARTIALLY_ISSUED/ISSUED/CANCELLED`；当前 BY_BOM 管理 API 直接返回领域状态，Proto 状态映射仍需在后续统一。

## 1. BOM 版本与生效时间

拆单时使用父工单的 `plannedStartTime` 作为业务生效时点；为空时使用拆单时刻。

候选 BOM 必须同时满足：

- `productCode` 与父工单产品编码一致。
- `bomType = MAIN`。
- `status = ACTIVE` 且 `versionStatus = ACTIVE`。
- `effectiveDate` 为空或不晚于业务生效时点。
- `expiryDate` 为空或晚于业务生效时点，失效时间按左闭右开区间处理。

如果拆分规则指定 `bomId`，必须按该 ID 读取 BOM 并校验以上条件；指定 BOM 不匹配时直接失败，不回退到其他版本。如果规则未指定 BOM，则按产品和生效时间解析候选版本，必须恰好命中一个；零个或多个都失败，禁止静默选择最新版本。

拆分结果及物料需求必须保存 BOM ID、版本号和生效时点快照，后续 BOM 升版不得改变既有工单的物料需求。

## 2. 单位与换算

当前仓库没有可用于校验库存基本单位的统一物料主数据，因此不能根据 `unitName` 文本或替代料换算率推测单位关系。

建议第一阶段采用严格单位契约：

- BOM 明细的 `unitCode` 必须非空。
- 物料需求明细原样保存 BOM 的 `unitCode/unitName`。
- 该单位同时作为库存领料单位；不存在隐式单位换算。
- 若库存侧的基本单位与 BOM 单位不同，必须拒绝生成需求，不允许直接相乘或按单位名称猜测换算关系。

后续若需要支持不同单位，应由库存物料主数据提供物料维度的换算关系，至少包含物料编码、源单位、目标基本单位、换算因子、精度、生效区间和状态。换算关系应由库存域维护，MES 只消费明确的换算结果，避免复制第二套单位主数据。

## 3. 损耗率与数量精度

`scrapRate` 统一定义为 0 到 1 之间的比例，允许 0，不允许 1 或负数。

单个 BOM 明细的理论需求量：

`requiredQuantity = bomItem.quantity × workOrder.quantity ÷ (1 - scrapRate)`

计算与领料数量使用 `BigDecimal`，PostgreSQL 使用无固定 scale 的 `NUMERIC` 保存，避免 `DOUBLE PRECISION` 的累计误差。BOM 当前数量字段仍以 `Double` 输入，进入计算时通过 `BigDecimal.valueOf` 转换；除法采用 `DECIMAL128` 精度。当前缺少物料单位精度主数据，因此不按猜测的件/重量/体积精度取整，保留计算结果的十进制精度；子工单数量必须为整数，否则拒绝拆分。

物料需求的计划损耗量与实际领料损耗分开记录：`requiredQuantity` 包含 BOM 计划损耗，`scrapQuantity` 记录实际领料/生产过程中的报废，不得再对已含计划损耗的数量重复乘默认损耗率。

## 4. BOM 层级与子工单粒度

建议按 BOM 层级递归展开，`parentMaterialCode` 用于定位父级物料：

- `SUBASSEMBLY`：生成子工单，子工单产品编码/名称取 BOM 明细物料编码/名称。
- `MATERIAL` 与 `COMPONENT`：生成对应工单的物料需求明细。
- 子总成的下级明细归属到对应子工单，不重复计入父工单的物料需求。
- 子工单数量按父工单数量和 BOM 明细数量计算；数量无法按对应单位精度表示时失败，不得静默截断。
- BOM 中出现循环父子关系、缺失父级、重复物料行、无效单位或无效损耗率时，整个拆分失败。

仅包含 MATERIAL/COMPONENT、没有 SUBASSEMBLY 的 BOM 仍允许执行 BY_BOM，只生成父工单物料需求并取消父工单。

## 5. 物料需求持久化与状态

建议每个参与展开的工单最多关联一张物料需求单，依靠工单号唯一约束保证幂等。物料需求保存 BOM ID/版本快照、工单号、产品、计划数量、仓库/车间及明细单位、需求量和实际领料数量。

第一阶段采用以下状态流转：

- `DRAFT → CONFIRMED`：需求生成后由业务确认。
- `CONFIRMED → PARTIALLY_ISSUED → ISSUED`：按明细领料更新汇总状态。
- `DRAFT/CONFIRMED → CANCELLED`：仅在没有任何实际领料时允许取消。
- `PARTIALLY_ISSUED/ISSUED` 不允许直接取消；必须先完成退料/冲销流程。
- `ISSUED` 表示计划物料已全部发料；现有 `COMPLETED` 为兼容保留状态，后续状态统一时再移除。

实现前需统一领域枚举、Proto 枚举、数据库状态值和 API 映射，并修正当前 `cancel()` 的错误重置行为。

## 6. 事务与幂等

BY_BOM 拆单必须在一个事务内完成：

1. 锁定父工单并确认其为 DRAFT，且尚无子工单或已生成的物料需求。
2. 解析并校验 BOM 版本、生效时间、层级、单位和损耗率。
3. 计算全部子工单及物料需求，先完成全量校验。
4. 保存子工单和物料需求主/明细记录。
5. 保存父工单的拆分类型、拆分规则和 BOM 快照，并将父工单置为 CANCELLED。

任一步失败必须回滚全部写入。数据库应对工单号/物料需求关联建立唯一约束，防止并发拆分产生重复需求。物料需求确认、领料和取消操作也必须锁定需求单并在事务中更新主单与明细。

## 7. API 与管理端

- BY_BOM 规则创建必须显式指定 BOM ID，且仅允许 ACTIVE MAIN BOM；拆分时再次按计划开始时间确认其唯一有效性。
- 拆分执行仍使用现有 `splitRuleId` 契约，不接收客户端自行计算的物料数量。
- 物料需求已有按 ID/工单号查询、确认、领料、退料/冲销和取消入口；领料数量由服务端校验，不信任客户端传入的剩余数量。
- 管理端只展示当前启用且后端已实现的拆分策略；BY_BOM 规则必须绑定 BOM ID 才会展示。

## 已确定的第一阶段契约

- `SUBASSEMBLY` 生成子工单，`MATERIAL` 与 `COMPONENT` 生成物料需求。
- BOM 明细单位直接作为物料需求/领料单位，不执行隐式换算；不执行隐式换算；当前没有库存基本单位主数据，因此暂不宣称已校验库存单位一致性。
- 只有唯一有效的 MAIN BOM 可以用于拆分；指定 BOM 不匹配时失败，不回退其他版本。
- 不含 SUBASSEMBLY 的 BOM 仍允许执行 BY_BOM，只生成父工单物料需求并取消父工单。
- 物料需求取消状态使用 `CANCELLED`；已领料需求不得直接取消，已领数量必须通过退料/冲销接口处理。
- `scrapQuantity` 记录实际报废，不按固定比例自动生成；计划损耗只计入 `requiredQuantity`。

后续若业务要求 COMPONENT 也生成子工单，或要求 BOM 单位与库存单位自动换算，应先引入库存物料单位主数据及精度规则，再扩展本契约。
