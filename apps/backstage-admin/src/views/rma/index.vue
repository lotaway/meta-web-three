<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { getErrorMessage } from '@/utils/errorBoundary'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Plus, View, Check, Edit, Close } from '@element-plus/icons-vue'
import {
  getRmaListAPI,
  getRmaByIdAPI,
  createRmaAPI,
  submitRmaForInspectionAPI,
  recordRmaInspectionAPI,
  makeRmaDispositionAPI,
  executeRmaDispositionAPI,
  cancelRmaAPI,
  type RmaOrder,
  type RmaQueryParam,
  type RmaInspection,
  type RmaDisposition
} from '@/apis/rma'
import { formatDateTime } from '@/utils/datetime'
import { DISPOSITION_TYPE, RMA_STATUS, STATUS_TAG_TYPE_MAP, type TagType } from './constants'
import RmaFormDialog from './RmaFormDialog.vue'
import RmaDetailDialog from './RmaDetailDialog.vue'
import RmaInspectionDialog from './RmaInspectionDialog.vue'
import RmaDispositionDialog from './RmaDispositionDialog.vue'

const { t } = useI18n()
const listQuery = ref<RmaQueryParam>({ pageNum: 1, pageSize: 10 })
const list = ref<RmaOrder[]>([])
const listLoading = ref(true)
const total = ref(0)
const dialogVisible = ref(false)
const dialogTitle = ref('')
const dialogLoading = ref(false)
const detailVisible = ref(false)
const detailLoading = ref(false)
const detailData = ref<RmaOrder | null>(null)
const inspectionVisible = ref(false)
const dispositionVisible = ref(false)
const currentRmaId = ref<number | null>(null)
const actionLoading = ref(false)
const statusOptions = computed(() => [
  { label: t('rma.statusPENDING'), value: RMA_STATUS.PENDING },
  { label: t('rma.statusAWAITING_INSPECTION'), value: RMA_STATUS.AWAITING_INSPECTION },
  { label: t('rma.statusINSPECTED'), value: RMA_STATUS.INSPECTED },
  { label: t('rma.statusAWAITING_DISPOSITION'), value: RMA_STATUS.AWAITING_DISPOSITION },
  { label: t('rma.statusDISPOSED'), value: RMA_STATUS.DISPOSED },
  { label: t('rma.statusCOMPLETED'), value: RMA_STATUS.COMPLETED },
  { label: t('rma.statusCANCELLED'), value: RMA_STATUS.CANCELLED }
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
    const response = await getRmaListAPI(params)
    if (disposed || requestId !== listRequestId) return
    list.value = response.data.records ?? []
    total.value = response.data.total ?? 0
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load RMA orders:', error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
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
  currentRmaId.value = null
  dialogTitle.value = t('rma.createRma')
  dialogVisible.value = true
}

type RmaFormData = {
  orderNo: string
  returnType: string
  customerId: number | undefined
  customerName: string
  contactPhone: string
  reasonCode: string
  reasonDescription: string
  warehouseId: number | undefined
  items: Array<{ skuCode: string; skuName: string; expectedQuantity: number; unitPrice: number }>
}

const validateRmaForm = (form: RmaFormData) => {
  const validItems = form.items.length > 0 && form.items.every(item =>
    item.skuCode.trim() &&
    item.skuName.trim() &&
    Number.isSafeInteger(item.expectedQuantity) &&
    item.expectedQuantity > 0 &&
    Number.isFinite(item.unitPrice) &&
    item.unitPrice >= 0
  )
  if (
    !form.orderNo.trim() ||
    !form.returnType ||
    !isValidId(form.customerId) ||
    !form.customerName.trim() ||
    (form.warehouseId !== undefined && form.warehouseId !== null && !isValidId(form.warehouseId)) ||
    !validItems
  ) {
    ElMessage.warning(t('rma.fillRequiredFields'))
    return false
  }
  return true
}

const buildRmaPayload = (form: RmaFormData) => ({
  orderNo: form.orderNo.trim(),
  returnType: form.returnType,
  customerId: String(form.customerId),
  customerName: form.customerName.trim(),
  contactPhone: form.contactPhone.trim() || undefined,
  reasonCode: form.reasonCode.trim(),
  reasonDescription: form.reasonDescription.trim() || undefined,
  warehouseId: form.warehouseId ?? undefined,
  items: form.items.map(item => ({
    ...item,
    skuCode: item.skuCode.trim(),
    skuName: item.skuName.trim()
  }))
})

const handleSubmit = async (form: RmaFormData) => {
  if (dialogLoading.value || !validateRmaForm(form)) return
  dialogLoading.value = true
  try {
    await createRmaAPI(buildRmaPayload(form))
    if (disposed) return
    ElMessage.success(t('rma.createSuccess'))
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to create RMA order:', error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const handleView = async (row: RmaOrder) => {
  if (!isValidId(row.id)) {
    ElMessage.warning(t('rma.invalidRmaId'))
    return
  }
  const requestId = ++detailRequestId
  detailVisible.value = false
  detailData.value = null
  detailLoading.value = true
  try {
    const response = await getRmaByIdAPI(row.id)
    if (disposed || requestId !== detailRequestId) return
    detailData.value = response.data
    detailVisible.value = true
  } catch (error: unknown) {
    if (disposed || requestId !== detailRequestId) return
    console.error('Failed to load RMA detail:', error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
  } finally {
    if (!disposed && requestId === detailRequestId) detailLoading.value = false
  }
}

const runRmaAction = async (
  row: RmaOrder,
  confirmKey: string,
  successKey: string,
  action: (id: number) => Promise<unknown>
) => {
  if (!isValidId(row.id) || actionLoading.value) {
    if (!isValidId(row.id)) ElMessage.warning(t('rma.invalidRmaId'))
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
    console.error('Failed to process RMA order:', error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
  } finally {
    if (!disposed) actionLoading.value = false
  }
}

const handleSubmitInspection = (row: RmaOrder) =>
  runRmaAction(row, 'rma.confirmSubmitInspection', 'rma.submitSuccess', submitRmaForInspectionAPI)

const handleRecordInspection = (row: RmaOrder) => {
  if (!isValidId(row.id)) {
    ElMessage.warning(t('rma.invalidRmaId'))
    return
  }
  currentRmaId.value = row.id
  inspectionVisible.value = true
}

const submitInspection = async (form: Omit<RmaInspection, 'rmaId'>) => {
  const rmaId = currentRmaId.value
  if (!isValidId(rmaId) || dialogLoading.value) return
  if (!form.inspector.trim() || !form.result.trim()) {
    ElMessage.warning(t('rma.fillInspectionFields'))
    return
  }
  const totalInspected = form.totalInspected ?? 0
  const totalPassed = form.totalPassed ?? 0
  const totalFailed = form.totalFailed ?? 0
  if (
    !Number.isSafeInteger(totalInspected) ||
    totalInspected <= 0 ||
    !Number.isSafeInteger(totalPassed) ||
    totalPassed < 0 ||
    !Number.isSafeInteger(totalFailed) ||
    totalFailed < 0 ||
    totalPassed + totalFailed > totalInspected
  ) {
    ElMessage.warning(t('rma.invalidInspectionCounts'))
    return
  }
  dialogLoading.value = true
  try {
    await recordRmaInspectionAPI(rmaId, { ...form, rmaId })
    if (disposed) return
    ElMessage.success(t('rma.recordSuccess'))
    inspectionVisible.value = false
    await getList()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to record inspection:', error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const handleMakeDisposition = (row: RmaOrder) => {
  if (!isValidId(row.id)) {
    ElMessage.warning(t('rma.invalidRmaId'))
    return
  }
  currentRmaId.value = row.id
  dispositionVisible.value = true
}

const submitDisposition = async (form: Omit<RmaDisposition, 'rmaId'>) => {
  const rmaId = currentRmaId.value
  if (!isValidId(rmaId) || dialogLoading.value) return
  const dispositionBy = form.dispositionBy?.trim()
  if (!form.dispositionType.trim() || !dispositionBy) {
    ElMessage.warning(t('rma.fillDispositionFields'))
    return
  }
  if (form.refundAmount !== undefined && (!Number.isFinite(form.refundAmount) || form.refundAmount < 0)) {
    ElMessage.warning(t('rma.invalidRefundAmount'))
    return
  }
  if (
    form.dispositionType === DISPOSITION_TYPE.REPLACEMENT &&
    (!form.replacementSkuCode?.trim() || !Number.isSafeInteger(form.replacementQuantity) || (form.replacementQuantity ?? 0) <= 0)
  ) {
    ElMessage.warning(t('rma.invalidReplacementData'))
    return
  }
  dialogLoading.value = true
  try {
    await makeRmaDispositionAPI(rmaId, { ...form, dispositionBy, rmaId })
    if (disposed) return
    ElMessage.success(t('rma.dispositionSuccess'))
    dispositionVisible.value = false
    await getList()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to make disposition:', error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const handleExecuteDisposition = (row: RmaOrder) =>
  runRmaAction(row, 'rma.confirmExecuteDisposition', 'rma.executeSuccess', executeRmaDispositionAPI)

const handleCancel = (row: RmaOrder) =>
  runRmaAction(row, 'rma.confirmCancel', 'rma.cancelSuccess', cancelRmaAPI)

const getStatusType = (status: string): TagType =>
  STATUS_TAG_TYPE_MAP[status] || 'info'

const getStatusLabel = (status: string) =>
  t(`rma.status${status}`)

const formatAmount = (amount?: number) =>
  amount === undefined || amount === null ? '-' : '
</script>


<template>
  <div class="rma-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item :label="t('rma.rmaNo')">
          <el-input v-model="listQuery.rmaNo" :placeholder="t('common.placeholderSuffix') + t('rma.rmaNo')" clearable />
        </el-form-item>
        <el-form-item :label="t('rma.orderNo')">
          <el-input v-model="listQuery.orderNo" :placeholder="t('common.placeholderSuffix') + t('rma.orderNo')" clearable />
        </el-form-item>
        <el-form-item :label="t('rma.status')">
          <el-select v-model="listQuery.status" :placeholder="t('common.selectPlaceholder')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
          <el-button type="success" :icon="Plus" @click="handleAdd">{{ t('rma.createRma') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column :label="t('rma.rmaNo')" prop="rmaNo" min-width="140" />
        <el-table-column :label="t('rma.orderNo')" prop="orderNo" min-width="140" />
        <el-table-column :label="t('rma.returnType')" min-width="100">
          <template #default="{ row }">
            {{ t(`rma.returnType${row.returnType}`) || row.returnType || '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.customerName')" prop="customerName" min-width="120" />
        <el-table-column :label="t('rma.status')" min-width="130">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.totalQuantity')" min-width="90">
          <template #default="{ row }">
            {{ row.totalQuantity ?? '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.createdAt')" min-width="160">
          <template #default="{ row }">
            {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('common.operations')" width="300" fixed="right">
          <template #default="{ row }">
            <el-button type="primary" size="small" :icon="View" :loading="detailLoading" @click="handleView(row as RmaOrder)">
              {{ t('common.detail') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.PENDING"
              type="warning"
              size="small"
              :icon="Check"
              :loading="actionLoading" :loading="actionLoading" @click="handleSubmitInspection(row as RmaOrder)"
            >
              {{ t('rma.submitInspection') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.AWAITING_INSPECTION"
              type="primary"
              size="small"
              :icon="Edit"
              @click="handleRecordInspection(row as RmaOrder)"
            >
              {{ t('rma.recordInspection') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.INSPECTED"
              type="warning"
              size="small"
              :icon="Edit"
              @click="handleMakeDisposition(row as RmaOrder)"
            >
              {{ t('rma.makeDisposition') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.AWAITING_DISPOSITION"
              type="success"
              size="small"
              :icon="Check"
              :loading="actionLoading" :loading="actionLoading" @click="handleExecuteDisposition(row as RmaOrder)"
            >
              {{ t('rma.executeDisposition') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.PENDING || row.status === RMA_STATUS.AWAITING_INSPECTION"
              type="danger"
              size="small"
              :icon="Close"
              :loading="actionLoading" :loading="actionLoading" @click="handleCancel(row as RmaOrder)"
            >
              {{ t('rma.cancelRma') }}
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

    <RmaFormDialog
      v-model:visible="dialogVisible"
      :title="dialogTitle"
      :loading="dialogLoading"
      @submit="handleSubmit"
    />

    <RmaDetailDialog
      v-model:visible="detailVisible"
      :detail-data="detailData"
      v-loading="detailLoading"
    />

    <RmaInspectionDialog
      v-model:visible="inspectionVisible"
      :loading="dialogLoading"
      @submit="submitInspection"
    />

    <RmaDispositionDialog
      v-model:visible="dispositionVisible"
      :loading="dialogLoading"
      @submit="submitDisposition"
    />
  </div>
</template>

<style scoped>
.rma-container {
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
</style>
 + amount.toFixed(2)

onMounted(getList)
</script>


<template>
  <div class="rma-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item :label="t('rma.rmaNo')">
          <el-input v-model="listQuery.rmaNo" :placeholder="t('common.placeholderSuffix') + t('rma.rmaNo')" clearable />
        </el-form-item>
        <el-form-item :label="t('rma.orderNo')">
          <el-input v-model="listQuery.orderNo" :placeholder="t('common.placeholderSuffix') + t('rma.orderNo')" clearable />
        </el-form-item>
        <el-form-item :label="t('rma.status')">
          <el-select v-model="listQuery.status" :placeholder="t('common.selectPlaceholder')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
          <el-button type="success" :icon="Plus" @click="handleAdd">{{ t('rma.createRma') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column :label="t('rma.rmaNo')" prop="rmaNo" min-width="140" />
        <el-table-column :label="t('rma.orderNo')" prop="orderNo" min-width="140" />
        <el-table-column :label="t('rma.returnType')" min-width="100">
          <template #default="{ row }">
            {{ t(`rma.returnType${row.returnType}`) || row.returnType || '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.customerName')" prop="customerName" min-width="120" />
        <el-table-column :label="t('rma.status')" min-width="130">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.totalQuantity')" min-width="90">
          <template #default="{ row }">
            {{ row.totalQuantity ?? '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.createdAt')" min-width="160">
          <template #default="{ row }">
            {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('common.operations')" width="300" fixed="right">
          <template #default="{ row }">
            <el-button type="primary" size="small" :icon="View" @click="handleView(row as RmaOrder)">
              {{ t('common.detail') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.PENDING"
              type="warning"
              size="small"
              :icon="Check"
              :loading="actionLoading" :loading="actionLoading" @click="handleSubmitInspection(row as RmaOrder)"
            >
              {{ t('rma.submitInspection') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.AWAITING_INSPECTION"
              type="primary"
              size="small"
              :icon="Edit"
              @click="handleRecordInspection(row as RmaOrder)"
            >
              {{ t('rma.recordInspection') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.INSPECTED"
              type="warning"
              size="small"
              :icon="Edit"
              @click="handleMakeDisposition(row as RmaOrder)"
            >
              {{ t('rma.makeDisposition') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.AWAITING_DISPOSITION"
              type="success"
              size="small"
              :icon="Check"
              :loading="actionLoading" :loading="actionLoading" @click="handleExecuteDisposition(row as RmaOrder)"
            >
              {{ t('rma.executeDisposition') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.PENDING || row.status === RMA_STATUS.AWAITING_INSPECTION"
              type="danger"
              size="small"
              :icon="Close"
              :loading="actionLoading" :loading="actionLoading" @click="handleCancel(row as RmaOrder)"
            >
              {{ t('rma.cancelRma') }}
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

    <RmaFormDialog
      v-model:visible="dialogVisible"
      :title="dialogTitle"
      :loading="dialogLoading"
      @submit="handleSubmit"
    />

    <RmaDetailDialog
      v-model:visible="detailVisible"
      :detail-data="detailData"
      v-loading="detailLoading"
    />

    <RmaInspectionDialog
      v-model:visible="inspectionVisible"
      :loading="dialogLoading"
      @submit="submitInspection"
    />

    <RmaDispositionDialog
      v-model:visible="dispositionVisible"
      :loading="dialogLoading"
      @submit="submitDisposition"
    />
  </div>
</template>

<style scoped>
.rma-container {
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
</style>
 + amount.toFixed(2)

onMounted(getList)
</script>


<template>
  <div class="rma-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item :label="t('rma.rmaNo')">
          <el-input v-model="listQuery.rmaNo" :placeholder="t('common.placeholderSuffix') + t('rma.rmaNo')" clearable />
        </el-form-item>
        <el-form-item :label="t('rma.orderNo')">
          <el-input v-model="listQuery.orderNo" :placeholder="t('common.placeholderSuffix') + t('rma.orderNo')" clearable />
        </el-form-item>
        <el-form-item :label="t('rma.status')">
          <el-select v-model="listQuery.status" :placeholder="t('common.selectPlaceholder')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
          <el-button type="success" :icon="Plus" @click="handleAdd">{{ t('rma.createRma') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column :label="t('rma.rmaNo')" prop="rmaNo" min-width="140" />
        <el-table-column :label="t('rma.orderNo')" prop="orderNo" min-width="140" />
        <el-table-column :label="t('rma.returnType')" min-width="100">
          <template #default="{ row }">
            {{ t(`rma.returnType${row.returnType}`) || row.returnType || '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.customerName')" prop="customerName" min-width="120" />
        <el-table-column :label="t('rma.status')" min-width="130">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.totalQuantity')" min-width="90">
          <template #default="{ row }">
            {{ row.totalQuantity ?? '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.createdAt')" min-width="160">
          <template #default="{ row }">
            {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('common.operations')" width="300" fixed="right">
          <template #default="{ row }">
            <el-button type="primary" size="small" :icon="View" :loading="detailLoading" @click="handleView(row as RmaOrder)">
              {{ t('common.detail') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.PENDING"
              type="warning"
              size="small"
              :icon="Check"
              :loading="actionLoading" :loading="actionLoading" @click="handleSubmitInspection(row as RmaOrder)"
            >
              {{ t('rma.submitInspection') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.AWAITING_INSPECTION"
              type="primary"
              size="small"
              :icon="Edit"
              @click="handleRecordInspection(row as RmaOrder)"
            >
              {{ t('rma.recordInspection') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.INSPECTED"
              type="warning"
              size="small"
              :icon="Edit"
              @click="handleMakeDisposition(row as RmaOrder)"
            >
              {{ t('rma.makeDisposition') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.AWAITING_DISPOSITION"
              type="success"
              size="small"
              :icon="Check"
              :loading="actionLoading" :loading="actionLoading" @click="handleExecuteDisposition(row as RmaOrder)"
            >
              {{ t('rma.executeDisposition') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.PENDING || row.status === RMA_STATUS.AWAITING_INSPECTION"
              type="danger"
              size="small"
              :icon="Close"
              :loading="actionLoading" :loading="actionLoading" @click="handleCancel(row as RmaOrder)"
            >
              {{ t('rma.cancelRma') }}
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

    <RmaFormDialog
      v-model:visible="dialogVisible"
      :title="dialogTitle"
      :loading="dialogLoading"
      @submit="handleSubmit"
    />

    <RmaDetailDialog
      v-model:visible="detailVisible"
      :detail-data="detailData"
      v-loading="detailLoading"
    />

    <RmaInspectionDialog
      v-model:visible="inspectionVisible"
      :loading="dialogLoading"
      @submit="submitInspection"
    />

    <RmaDispositionDialog
      v-model:visible="dispositionVisible"
      :loading="dialogLoading"
      @submit="submitDisposition"
    />
  </div>
</template>

<style scoped>
.rma-container {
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
</style>
 + amount.toFixed(2)

onMounted(getList)
</script>


<template>
  <div class="rma-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item :label="t('rma.rmaNo')">
          <el-input v-model="listQuery.rmaNo" :placeholder="t('common.placeholderSuffix') + t('rma.rmaNo')" clearable />
        </el-form-item>
        <el-form-item :label="t('rma.orderNo')">
          <el-input v-model="listQuery.orderNo" :placeholder="t('common.placeholderSuffix') + t('rma.orderNo')" clearable />
        </el-form-item>
        <el-form-item :label="t('rma.status')">
          <el-select v-model="listQuery.status" :placeholder="t('common.selectPlaceholder')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
          <el-button type="success" :icon="Plus" @click="handleAdd">{{ t('rma.createRma') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column :label="t('rma.rmaNo')" prop="rmaNo" min-width="140" />
        <el-table-column :label="t('rma.orderNo')" prop="orderNo" min-width="140" />
        <el-table-column :label="t('rma.returnType')" min-width="100">
          <template #default="{ row }">
            {{ t(`rma.returnType${row.returnType}`) || row.returnType || '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.customerName')" prop="customerName" min-width="120" />
        <el-table-column :label="t('rma.status')" min-width="130">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.totalQuantity')" min-width="90">
          <template #default="{ row }">
            {{ row.totalQuantity ?? '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.createdAt')" min-width="160">
          <template #default="{ row }">
            {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('common.operations')" width="300" fixed="right">
          <template #default="{ row }">
            <el-button type="primary" size="small" :icon="View" @click="handleView(row as RmaOrder)">
              {{ t('common.detail') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.PENDING"
              type="warning"
              size="small"
              :icon="Check"
              :loading="actionLoading" :loading="actionLoading" @click="handleSubmitInspection(row as RmaOrder)"
            >
              {{ t('rma.submitInspection') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.AWAITING_INSPECTION"
              type="primary"
              size="small"
              :icon="Edit"
              @click="handleRecordInspection(row as RmaOrder)"
            >
              {{ t('rma.recordInspection') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.INSPECTED"
              type="warning"
              size="small"
              :icon="Edit"
              @click="handleMakeDisposition(row as RmaOrder)"
            >
              {{ t('rma.makeDisposition') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.AWAITING_DISPOSITION"
              type="success"
              size="small"
              :icon="Check"
              :loading="actionLoading" :loading="actionLoading" @click="handleExecuteDisposition(row as RmaOrder)"
            >
              {{ t('rma.executeDisposition') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.PENDING || row.status === RMA_STATUS.AWAITING_INSPECTION"
              type="danger"
              size="small"
              :icon="Close"
              :loading="actionLoading" :loading="actionLoading" @click="handleCancel(row as RmaOrder)"
            >
              {{ t('rma.cancelRma') }}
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

    <RmaFormDialog
      v-model:visible="dialogVisible"
      :title="dialogTitle"
      :loading="dialogLoading"
      @submit="handleSubmit"
    />

    <RmaDetailDialog
      v-model:visible="detailVisible"
      :detail-data="detailData"
      v-loading="detailLoading"
    />

    <RmaInspectionDialog
      v-model:visible="inspectionVisible"
      :loading="dialogLoading"
      @submit="submitInspection"
    />

    <RmaDispositionDialog
      v-model:visible="dispositionVisible"
      :loading="dialogLoading"
      @submit="submitDisposition"
    />
  </div>
</template>

<style scoped>
.rma-container {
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
</style>
