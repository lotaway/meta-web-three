<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Plus, View, Edit, Check, Close } from '@element-plus/icons-vue'
import {
  getDomListAPI,
  getDomByIdAPI,
  createDomOrderAPI,
  checkDomAvailabilityAPI,
  sourceDomOrderAPI,
  approveDomFulfillmentAPI,
  cancelDomOrderAPI,
  type DomOrder,
  type DomQueryParam
} from '@/apis/dom'
import { formatDateTime } from '@/utils/datetime'

const { t } = useI18n()
const listQuery = ref<DomQueryParam>({ pageNum: 1, pageSize: 10 })
const list = ref<DomOrder[]>([])
const listLoading = ref(true)
const total = ref(0)
const dialogVisible = ref(false)
const dialogTitle = ref('')
const dialogLoading = ref(false)
const detailVisible = ref(false)
const detailLoading = ref(false)
const detailData = ref<DomOrder | null>(null)
const actionLoading = ref(false)
const formData = ref<DomOrder>({
  domOrderNo: '',
  originalOrderNo: '',
  customerId: '',
  customerName: '',
  region: '',
  sourcingStrategy: 'NEAREST_WAREHOUSE',
  status: 'PENDING',
  lines: []
})
const strategyOptions = computed(() => [
  { label: t('dom.strategyNEAREST_WAREHOUSE'), value: 'NEAREST_WAREHOUSE' },
  { label: t('dom.strategyLOWEST_COST'), value: 'LOWEST_COST' },
  { label: t('dom.strategyBALANCED'), value: 'BALANCED' }
])
const statusOptions = computed(() => [
  { label: t('dom.statusPENDING'), value: 'PENDING' },
  { label: t('dom.statusATP_FAILED'), value: 'ATP_FAILED' },
  { label: t('dom.statusSOURCING'), value: 'SOURCING' },
  { label: t('dom.statusSOURCING_COMPLETED'), value: 'SOURCING_COMPLETED' },
  { label: t('dom.statusFULFILLED'), value: 'FULFILLED' },
  { label: t('dom.statusCANCELLED'), value: 'CANCELLED' }
])

let disposed = false
let listRequestId = 0
let detailRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  detailRequestId += 1
})

const isValidId = (id: unknown): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const isDismissed = (error: unknown) => error === 'cancel' || error === 'close'

const getList = async () => {
  const requestId = ++listRequestId
  const params = { ...listQuery.value }
  listLoading.value = true
  try {
    const response = await getDomListAPI(params)
    if (disposed || requestId !== listRequestId) return
    list.value = response.data.records ?? []
    total.value = response.data.total ?? 0
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load DOM orders:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

const handleSearch = () => {
  listQuery.value.pageNum = 1
  getList()
}

const handleReset = () => {
  listQuery.value = { pageNum: 1, pageSize: 10 }
  getList()
}

const handlePageChange = (page: number) => {
  listQuery.value.pageNum = page
  getList()
}

const handleSizeChange = (size: number) => {
  listQuery.value.pageNum = 1
  listQuery.value.pageSize = size
  getList()
}

const handleAdd = () => {
  detailRequestId += 1
  detailLoading.value = false
  detailVisible.value = false
  detailData.value = null
  dialogLoading.value = false
  dialogTitle.value = t('dom.createDom')
  formData.value = {
    domOrderNo: '',
    originalOrderNo: '',
    customerId: '',
    customerName: '',
    region: '',
    sourcingStrategy: 'NEAREST_WAREHOUSE',
    status: 'PENDING',
    lines: []
  }
  dialogVisible.value = true
}

const buildDomOrderPayload = () => ({
  originalOrderNo: formData.value.originalOrderNo.trim(),
  customerId: formData.value.customerId.trim(),
  customerName: formData.value.customerName.trim(),
  region: formData.value.region?.trim() || undefined,
  sourcingStrategy: formData.value.sourcingStrategy,
  items: (formData.value.lines ?? []).map(item => ({
    skuCode: item.skuCode.trim(),
    skuName: item.skuName.trim(),
    quantity: item.quantity,
    unitPrice: item.unitPrice ?? 0
  }))
})

const validateDomOrder = () => {
  const form = formData.value
  const lines = form.lines ?? []
  const validLines = lines.length > 0 && lines.every(item =>
    item.skuCode.trim() &&
    item.skuName.trim() &&
    Number.isSafeInteger(item.quantity) &&
    item.quantity > 0 &&
    Number.isFinite(item.unitPrice ?? 0) &&
    (item.unitPrice ?? 0) >= 0
  )
  if (!form.originalOrderNo.trim() || !form.customerId.trim() || !form.customerName.trim() || !validLines) {
    ElMessage.warning(t('dom.fillRequiredFields'))
    return false
  }
  return true
}

const handleSubmit = async () => {
  if (dialogLoading.value || !validateDomOrder()) return
  dialogLoading.value = true
  try {
    await createDomOrderAPI(buildDomOrderPayload())
    if (disposed) return
    ElMessage.success(t('dom.createSuccess'))
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to create DOM order:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const handleView = async (row: DomOrder) => {
  if (!isValidId(row.id)) {
    ElMessage.warning(t('dom.invalidOrderId'))
    return
  }
  const requestId = ++detailRequestId
  detailVisible.value = false
  detailData.value = null
  detailLoading.value = true
  try {
    const response = await getDomByIdAPI(row.id)
    if (disposed || requestId !== detailRequestId) return
    detailData.value = response.data
    detailVisible.value = true
  } catch (error: unknown) {
    if (disposed || requestId !== detailRequestId) return
    console.error('Failed to load DOM order detail:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    if (!disposed && requestId === detailRequestId) detailLoading.value = false
  }
}

const runOrderAction = async (
  row: DomOrder,
  confirmKey: string,
  successKey: string,
  action: (id: number) => Promise<unknown>
) => {
  if (!isValidId(row.id) || actionLoading.value) {
    if (!isValidId(row.id)) ElMessage.warning(t('dom.invalidOrderId'))
    return
  }
  const id = row.id
  actionLoading.value = true
  try {
    await ElMessageBox.confirm(t(confirmKey), t('common.confirm'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await action(id)
    if (disposed) return
    ElMessage.success(t(successKey))
    await getList()
  } catch (error: unknown) {
    if (disposed || isDismissed(error)) return
    console.error('Failed to process DOM order:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    if (!disposed) actionLoading.value = false
  }
}

const handleCheckAtp = (row: DomOrder) =>
  runOrderAction(row, 'dom.confirmCheckAtp', 'dom.atpCheckSuccess', checkDomAvailabilityAPI)

const handleSourceOrder = (row: DomOrder) =>
  runOrderAction(row, 'dom.confirmSource', 'dom.sourceSuccess', sourceDomOrderAPI)

const handleApproveFulfillment = (row: DomOrder) =>
  runOrderAction(row, 'dom.confirmApprove', 'dom.approveSuccess', approveDomFulfillmentAPI)

const handleCancel = (row: DomOrder) =>
  runOrderAction(row, 'dom.confirmCancel', 'dom.cancelSuccess', cancelDomOrderAPI)

const addItem = () => {
  formData.value.lines ??= []
  formData.value.lines.push({ skuCode: '', skuName: '', quantity: 1, unitPrice: 0 })
}

const removeItem = (index: number) => {
  formData.value.lines?.splice(index, 1)
}

type StatusTagType = 'primary' | 'success' | 'warning' | 'danger' | 'info'

const getStatusType = (status: string): StatusTagType => {
  const statusMap: Record<string, StatusTagType> = {
    PENDING: 'info',
    ATP_FAILED: 'danger',
    SOURCING: 'warning',
    SOURCING_COMPLETED: 'primary',
    FULFILLED: 'success',
    CANCELLED: 'info'
  }
  return statusMap[status] || 'info'
}

const getStatusLabel = (status: string) => t(`dom.status${status}`)

const formatAmount = (amount?: number) =>
  amount === undefined || amount === null ? '-' : `${amount.toFixed(2)}`

onMounted(getList)
</script>


<template>
  <div class="dom-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item :label="t('dom.domOrderNo')">
          <el-input v-model="listQuery.domOrderNo" :placeholder="t('common.placeholderSuffix') + t('dom.domOrderNo')" clearable />
        </el-form-item>
        <el-form-item :label="t('dom.status')">
          <el-select v-model="listQuery.status" :placeholder="t('common.selectPlaceholder')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
          <el-button type="success" :icon="Plus" @click="handleAdd">{{ t('dom.createDom') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column :label="t('dom.domOrderNo')" prop="domOrderNo" min-width="140" />
        <el-table-column :label="t('dom.originalOrderNo')" prop="originalOrderNo" min-width="140" />
        <el-table-column :label="t('dom.customerName')" prop="customerName" min-width="120" />
        <el-table-column :label="t('dom.status')" min-width="130">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column :label="t('dom.sourcingStrategy')" min-width="130">
          <template #default="{ row }">
            {{ t(`dom.strategy${row.sourcingStrategy}`) || row.sourcingStrategy || '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('dom.region')" prop="region" min-width="100" />
        <el-table-column :label="t('dom.totalAmount')" min-width="100">
          <template #default="{ row }">
            {{ formatAmount(row.totalAmount) }}
          </template>
        </el-table-column>
        <el-table-column :label="t('common.createdAt')" min-width="160">
          <template #default="{ row }">
            {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('common.operations')" width="300" fixed="right">
          <template #default="{ row }">
            <el-button type="primary" size="small" :icon="View" @click="handleView(row as DomOrder)">
              {{ t('common.detail') }}
            </el-button>
            <el-button
              v-if="row.status === 'PENDING'"
              type="warning"
              size="small"
              :icon="Check"
               :loading="actionLoading" @click="handleCheckAtp(row as DomOrder)"
            >
              {{ t('dom.checkAtp') }}
            </el-button>
            <el-button
              v-if="row.status === 'SOURCING'"
              type="primary"
              size="small"
              :icon="Edit"
               :loading="actionLoading" @click="handleSourceOrder(row as DomOrder)"
            >
              {{ t('dom.sourceOrder') }}
            </el-button>
            <el-button
              v-if="row.status === 'SOURCING_COMPLETED'"
              type="success"
              size="small"
              :icon="Check"
               :loading="actionLoading" @click="handleApproveFulfillment(row as DomOrder)"
            >
              {{ t('dom.approveFulfillment') }}
            </el-button>
            <el-button
              v-if="row.status === 'PENDING' || row.status === 'ATP_FAILED'"
              type="danger"
              size="small"
              :icon="Close"
               :loading="actionLoading" @click="handleCancel(row as DomOrder)"
            >
              {{ t('dom.cancelDom') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-pagination
        v-model:current-page="listQuery.pageNum"
        v-model:page-size="listQuery.pageSize"
        :total="total"
        :page-sizes="[10, 20, 50, 100]"
        layout="total, sizes, prev, pager, next, jumper"
        @current-change="handlePageChange"
        @size-change="handleSizeChange"
      />
    </el-card>

    <el-dialog
      v-model="dialogVisible"
      v-loading="dialogLoading"
      :title="dialogTitle"
      width="min(700px, calc(100vw - 32px))"
      :close-on-click-modal="false"
    >
      <el-form :model="formData" label-width="140px">
        <el-form-item :label="t('dom.originalOrderNo')" required>
          <el-input v-model="formData.originalOrderNo" :placeholder="t('common.placeholderSuffix') + t('dom.originalOrderNo')" />
        </el-form-item>
        <el-form-item :label="t('dom.customerId')" required>
          <el-input v-model="formData.customerId" :placeholder="t('common.placeholderSuffix') + t('dom.customerId')" />
        </el-form-item>
        <el-form-item :label="t('dom.customerName')" required>
          <el-input v-model="formData.customerName" :placeholder="t('common.placeholderSuffix') + t('dom.customerName')" />
        </el-form-item>
        <el-form-item :label="t('dom.region')">
          <el-input v-model="formData.region" :placeholder="t('common.placeholderSuffix') + t('dom.region')" />
        </el-form-item>
        <el-form-item :label="t('dom.sourcingStrategy')" required>
          <el-select v-model="formData.sourcingStrategy">
            <el-option v-for="item in strategyOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('dom.items')" required>
          <div class="items-wrapper">
            <div v-for="(item, index) in formData.lines" :key="index" class="item-row">
              <el-input v-model="item.skuCode" :placeholder="t('dom.skuCode')" style="width: 120px" />
              <el-input v-model="item.skuName" :placeholder="t('dom.skuName')" style="width: 140px" />
              <el-input-number v-model="item.quantity" :min="1" :max="99999" size="small" />
              <el-input-number v-model="item.unitPrice" :min="0" :precision="2" size="small" />
              <el-button type="danger" size="small" :icon="Close" @click="removeItem(index)" />
            </div>
            <el-button type="primary" size="small" @click="addItem">{{ t('dom.addItem') }}</el-button>
          </div>
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="dialogLoading" @click="handleSubmit">{{ t('common.submit') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog
      v-model="detailVisible"
      v-loading="detailLoading"
      :title="t('dom.viewDom')"
      width="min(800px, calc(100vw - 32px))"
      :close-on-click-modal="false"
    >
      <template v-if="detailData">
        <el-descriptions :column="2" border>
          <el-descriptions-item :label="t('dom.domOrderNo')">{{ detailData.domOrderNo }}</el-descriptions-item>
          <el-descriptions-item :label="t('dom.originalOrderNo')">{{ detailData.originalOrderNo }}</el-descriptions-item>
          <el-descriptions-item :label="t('dom.customerName')">{{ detailData.customerName }}</el-descriptions-item>
          <el-descriptions-item :label="t('dom.region')">{{ detailData.region || '-' }}</el-descriptions-item>
          <el-descriptions-item :label="t('dom.sourcingStrategy')">{{ t(`dom.strategy${detailData.sourcingStrategy}`) || detailData.sourcingStrategy || '-' }}</el-descriptions-item>
          <el-descriptions-item :label="t('dom.status')">
            <el-tag :type="getStatusType(detailData.status)">{{ getStatusLabel(detailData.status) }}</el-tag>
          </el-descriptions-item>
          <el-descriptions-item :label="t('dom.totalAmount')">{{ formatAmount(detailData.totalAmount) }}</el-descriptions-item>
        </el-descriptions>
        <el-table :data="detailData.lines || []" border stripe class="detail-items-table">
          <el-table-column :label="t('dom.skuCode')" prop="skuCode" min-width="120" />
          <el-table-column :label="t('dom.skuName')" prop="skuName" min-width="140" />
          <el-table-column :label="t('dom.quantity')" prop="quantity" min-width="80" />
          <el-table-column :label="t('dom.unitPrice')" min-width="100">
            <template #default="{ row }">{{ formatAmount(row.unitPrice) }}</template>
          </el-table-column>
        </el-table>
        <div v-if="detailData.fulfillmentPlan" class="fulfillment-section">
          <h4>{{ t('dom.fulfillmentPlan') }}</h4>
          <el-descriptions :column="3" border size="small">
            <el-descriptions-item :label="t('dom.totalLines')">{{ detailData.fulfillmentPlan.totalLines }}</el-descriptions-item>
            <el-descriptions-item :label="t('dom.fulfilledLines')">{{ detailData.fulfillmentPlan.fulfilledLines }}</el-descriptions-item>
            <el-descriptions-item :label="t('dom.unfulfilledLines')">{{ detailData.fulfillmentPlan.unfulfilledLines }}</el-descriptions-item>
            <el-descriptions-item :label="t('dom.status')">{{ detailData.fulfillmentPlan.status }}</el-descriptions-item>
          </el-descriptions>
        </div>
      </template>
      <template #footer>
        <el-button @click="detailVisible = false">{{ t('common.close') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.dom-container {
  padding: 20px;
}

.search-card {
  margin-bottom: 20px;
}

.search-form {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.table-card {
  min-height: 400px;
}

.detail-items-table {
  margin-top: 16px;
}

.fulfillment-section {
  margin-top: 16px;
}

.fulfillment-section h4 {
  margin-bottom: 8px;
}

.items-wrapper {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.item-row {
  display: flex;
  gap: 8px;
  align-items: center;
}
</style>
