<script setup lang="ts">
import { ref, onBeforeUnmount, onMounted, computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Refresh, View, Check, Close } from '@element-plus/icons-vue'
import {
  getAfterSaleListAPI,
  getAfterSaleByIdAPI,
  getAfterSaleStatisticsAPI,
  processAfterSaleAPI,
  batchApproveAfterSaleAPI,
  batchRejectAfterSaleAPI,
  type AfterSale,
  type AfterSaleQueryParam,
  type AfterSaleStatistic,
  type AfterSaleProcessParam
} from '@/apis/afterSale'
import { formatDateTime } from '@/utils/datetime'

const { t } = useI18n()

let disposed = false
let listRequestId = 0
let statisticsRequestId = 0
let detailRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  statisticsRequestId += 1
  detailRequestId += 1
})

const listQuery = ref<AfterSaleQueryParam>({
  pageNum: 1,
  pageSize: 10
})

const list = ref<AfterSale[]>([])
const listLoading = ref(true)
const total = ref(0)
const statistics = ref<AfterSaleStatistic | null>(null)

const statusOptions = computed(() => [
  { label: t('afterSaleManagement.status.pending'), value: 1, type: 'warning' },
  { label: t('afterSaleManagement.status.processing'), value: 2, type: 'primary' },
  { label: t('afterSaleManagement.status.approved'), value: 3, type: 'success' },
  { label: t('afterSaleManagement.status.rejected'), value: 4, type: 'danger' },
  { label: t('afterSaleManagement.status.completed'), value: 5, type: 'info' },
  { label: t('afterSaleManagement.status.cancelled'), value: 6, type: 'info' }
])

const typeOptions = computed(() => [
  { label: t('afterSaleManagement.type.returnRefund'), value: 1 },
  { label: t('afterSaleManagement.type.exchange'), value: 2 },
  { label: t('afterSaleManagement.type.refundOnly'), value: 3 }
])

const multipleSelection = ref<AfterSale[]>([])

const dialogVisible = ref(false)
const dialogLoading = ref(false)
const detailMode = ref(false)
const currentAfterSale = ref<AfterSale | null>(null)

const processForm = ref<AfterSaleProcessParam>({
  id: 0,
  status: 3,
  rejectReason: '',
  remark: ''
})

const getList = async () => {
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const response = await getAfterSaleListAPI(listQuery.value)
    if (disposed || requestId !== listRequestId) return
    list.value = response.data.data || []
    total.value = response.data.total || 0
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load after-sale list:', error)
    ElMessage.error(t('afterSaleManagement.loadListFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

const getStatistics = async () => {
  const requestId = ++statisticsRequestId
  try {
    const response = await getAfterSaleStatisticsAPI()
    if (disposed || requestId !== statisticsRequestId) return
    statistics.value = response.data
  } catch (error: unknown) {
    if (disposed || requestId !== statisticsRequestId) return
    console.error('Failed to load after-sale statistics:', error)
    ElMessage.error(t('afterSaleManagement.loadStatisticsFailed'))
  }
}

onMounted(() => {
  getList()
  getStatistics()
})

const handleSearch = () => {
  listQuery.value.pageNum = 1
  getList()
}

const handleReset = () => {
  listQuery.value = {
    pageNum: 1,
    pageSize: 10
  }
  getList()
}

const handleSelectionChange = (val: AfterSale[]) => {
  multipleSelection.value = val
}

const handleView = async (row: AfterSale) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) return
  const requestId = ++detailRequestId
  currentAfterSale.value = row
  detailMode.value = true
  dialogVisible.value = true
  dialogLoading.value = true
  try {
    const response = await getAfterSaleByIdAPI(row.id)
    if (disposed || requestId !== detailRequestId) return
    currentAfterSale.value = response.data
  } catch (error: unknown) {
    if (disposed || requestId !== detailRequestId) return
    console.error('Failed to load after-sale details:', error)
    ElMessage.error(t('afterSaleManagement.loadDetailsFailed'))
  } finally {
    if (!disposed && requestId === detailRequestId) dialogLoading.value = false
  }
}

const handleProcess = async (row: AfterSale) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) return
  const requestId = ++detailRequestId
  currentAfterSale.value = row
  processForm.value = {
    id: row.id,
    status: 3,
    rejectReason: '',
    remark: ''
  }
  detailMode.value = false
  dialogVisible.value = true
  dialogLoading.value = true
  try {
    const response = await getAfterSaleByIdAPI(row.id)
    if (disposed || requestId !== detailRequestId) return
    currentAfterSale.value = response.data
  } catch (error: unknown) {
    if (disposed || requestId !== detailRequestId) return
    console.error('Failed to load after-sale details:', error)
    ElMessage.error(t('afterSaleManagement.loadDetailsFailed'))
  } finally {
    if (!disposed && requestId === detailRequestId) dialogLoading.value = false
  }
}

const handleSubmitProcess = async () => {
  if (!currentAfterSale.value || !Number.isSafeInteger(processForm.value.id) || processForm.value.id <= 0) return
  if (processForm.value.status === 4 && !processForm.value.rejectReason.trim()) {
    ElMessage.warning(t('afterSaleManagement.rejectReasonRequired'))
    return
  }
  dialogLoading.value = true
  try {
    await processAfterSaleAPI(processForm.value)
    ElMessage.success(t('afterSaleManagement.processSuccess'))
    dialogVisible.value = false
    getList()
    getStatistics()
  } catch (error: unknown) {
    console.error('Failed to process after-sale:', error)
    ElMessage.error(t('afterSaleManagement.processFailed'))
  } finally {
    dialogLoading.value = false
  }
}

const getSelectedAfterSaleIds = () => multipleSelection.value.map(item => item.id).filter((id): id is number => typeof id === 'number' && Number.isSafeInteger(id) && id > 0)

const confirmBatchApprove = () => ElMessageBox.confirm(t('afterSaleManagement.batchApproveConfirm'), t('common.confirm'), {
  confirmButtonText: t('common.confirm'),
  cancelButtonText: t('common.cancel'),
  type: 'warning'
})

const confirmBatchReject = () => ElMessageBox.prompt(t('afterSaleManagement.batchRejectPrompt'), t('afterSaleManagement.batchRejectTitle'), {
  confirmButtonText: t('common.confirm'),
  cancelButtonText: t('common.cancel'),
  inputPattern: /.+/,
  inputErrorMessage: t('afterSaleManagement.rejectReasonRequired')
})

const handleBatchApprove = async () => {
  const ids = getSelectedAfterSaleIds()
  if (ids.length === 0) {
    ElMessage.warning(t('afterSaleManagement.selectItemsToApprove'))
    return
  }
  try {
    await confirmBatchApprove()
    await batchApproveAfterSaleAPI(ids)
    ElMessage.success(t('afterSaleManagement.batchApproveSuccess'))
    getList()
    getStatistics()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to batch approve after-sale applications:', error)
    ElMessage.error(t('afterSaleManagement.batchApproveFailed'))
  }
}

const handleBatchReject = async () => {
  const ids = getSelectedAfterSaleIds()
  if (ids.length === 0) {
    ElMessage.warning(t('afterSaleManagement.selectItemsToReject'))
    return
  }
  try {
    const { value: reason } = await confirmBatchReject()
    await batchRejectAfterSaleAPI(ids, reason)
    ElMessage.success(t('afterSaleManagement.batchRejectSuccess'))
    getList()
    getStatistics()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to batch reject after-sale applications:', error)
    ElMessage.error(t('afterSaleManagement.batchRejectFailed'))
  }
}

const getStatusType = (status: number): 'success' | 'warning' | 'info' | 'danger' | 'primary' | undefined => {
  const map: Record<number, 'success' | 'warning' | 'info' | 'danger' | 'primary'> = {
    1: 'warning',
    2: 'primary',
    3: 'success',
    4: 'danger',
    5: 'info',
    6: 'info'
  }
  return map[status]
}

const formatStatus = (status: number): string => {
  return statusOptions.value.find(item => item.value === status)?.label || t('afterSaleManagement.unknown')
}

const formatType = (type: number): string => {
  return typeOptions.value.find(item => item.value === type)?.label || t('afterSaleManagement.unknown')
}

const formatAmount = (amount: number | undefined): string => {
  if (amount === undefined || amount === null) return '¥0.00'
  return `¥${(amount / 100).toFixed(2)}`
}
</script>

<template>
  <div class="after-sale-container">

    <el-row :gutter="20" class="statistics-row">
      <el-col :xs="24" :sm="12" :md="6">
        <el-card class="stat-card">
          <div class="stat-content">
            <div class="stat-value">{{ statistics?.totalCount || 0 }}</div>
            <div class="stat-label">{{ t('afterSaleManagement.totalApplications') }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card class="stat-card stat-pending">
          <div class="stat-content">
            <div class="stat-value">{{ statistics?.pendingCount || 0 }}</div>
            <div class="stat-label">{{ t('afterSaleManagement.status.pending') }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card class="stat-card stat-processing">
          <div class="stat-content">
            <div class="stat-value">{{ statistics?.processingCount || 0 }}</div>
            <div class="stat-label">{{ t('afterSaleManagement.status.processing') }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card class="stat-card stat-refund">
          <div class="stat-content">
            <div class="stat-value">{{ formatAmount(statistics?.totalRefundAmount) }}</div>
            <div class="stat-label">{{ t('afterSaleManagement.totalRefund') }}</div>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item  :label="t('afterSaleManagement.statusLabel')">
          <el-select v-model="listQuery.status"  :placeholder="t('afterSaleManagement.selectStatus')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item  :label="t('afterSaleManagement.typeLabel')">
          <el-select v-model="listQuery.type"  :placeholder="t('afterSaleManagement.selectType')" clearable>
            <el-option v-for="item in typeOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item  :label="t('afterSaleManagement.orderNo')">
          <el-input v-model="listQuery.orderNo"  :placeholder="t('afterSaleManagement.orderNo')" clearable />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('afterSaleManagement.search') }}</el-button>
          <el-button :icon="Refresh" @click="handleReset">{{ t('afterSaleManagement.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <div class="toolbar">
        <el-button type="success" :icon="Check" @click="handleBatchApprove" :disabled="multipleSelection.length === 0">
          {{ t('afterSaleManagement.batchApprove') }}
        </el-button>
        <el-button type="danger" :icon="Close" @click="handleBatchReject" :disabled="multipleSelection.length === 0">
          {{ t('afterSaleManagement.batchReject') }}
        </el-button>
      </div>

      <el-table v-loading="listLoading" :data="list" border stripe @selection-change="handleSelectionChange">
        <el-table-column type="selection" width="55" />
        <el-table-column prop="id"  :label="t('afterSaleManagement.id')" width="80" />
        <el-table-column prop="orderNo"  :label="t('afterSaleManagement.orderNo')" width="150" />
        <el-table-column prop="productName"  :label="t('afterSaleManagement.product')" min-width="150" />
        <el-table-column prop="quantity"  :label="t('afterSaleManagement.quantity')" width="60" />
        <el-table-column  :label="t('afterSaleManagement.refundAmount')" width="120">
          <template #default="{ row }">
            {{ formatAmount(row.refundAmount) }}
          </template>
        </el-table-column>
        <el-table-column prop="afterSaleTypeDesc"  :label="t('afterSaleManagement.typeLabel')" width="120">
          <template #default="{ row }">
            {{ row.afterSaleTypeDesc || formatType(row.afterSaleType) }}
          </template>
        </el-table-column>
        <el-table-column prop="afterSaleStatusDesc"  :label="t('afterSaleManagement.statusLabel')" width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.afterSaleStatus)">
              {{ row.afterSaleStatusDesc || formatStatus(row.afterSaleStatus) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="applyTime"  :label="t('afterSaleManagement.applyTime')" width="170">
          <template #default="{ row }">
            {{ row.applyTime ? formatDateTime(row.applyTime) : '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('common.actions')" width="180" fixed="right">
          <template #default="{ row }">
            <el-button link type="primary" size="small" :icon="View" @click="handleView(row as AfterSale)">{{ t('afterSaleManagement.view') }}</el-button>
            <el-button v-if="row.afterSaleStatus === 1 || row.afterSaleStatus === 2"
              link type="success" size="small" :icon="Check" @click="handleProcess(row as AfterSale)">{{ t('afterSaleManagement.process') }}</el-button>
          </template>
        </el-table-column>
      </el-table>

      <el-pagination
        v-model:current-page="listQuery.pageNum"
        v-model:page-size="listQuery.pageSize"
        :total="total"
        :page-sizes="[10, 20, 50]"
        layout="total, sizes, prev, pager, next, jumper"
        @size-change="getList"
        @current-change="getList"
        style="margin-top: 20px; justify-content: flex-end"
      />
    </el-card>

    <el-dialog
      v-model="dialogVisible"
      :title="detailMode ? t('afterSaleManagement.detailTitle') : t('afterSaleManagement.processTitle')"
      width="min(700px, calc(100vw - 32px))"
      :close-on-click-modal="false"
    >
      <div v-if="currentAfterSale" v-loading="dialogLoading">
        <el-descriptions :column="2" border>
          <el-descriptions-item  :label="t('afterSaleManagement.id')">{{ currentAfterSale.id }}</el-descriptions-item>
          <el-descriptions-item  :label="t('afterSaleManagement.orderNo')">{{ currentAfterSale.orderNo }}</el-descriptions-item>
          <el-descriptions-item  :label="t('afterSaleManagement.product')">{{ currentAfterSale.productName }}</el-descriptions-item>
          <el-descriptions-item  :label="t('afterSaleManagement.quantity')">{{ currentAfterSale.quantity }}</el-descriptions-item>
          <el-descriptions-item  :label="t('afterSaleManagement.refundAmount')">{{ formatAmount(currentAfterSale.refundAmount) }}</el-descriptions-item>
          <el-descriptions-item  :label="t('afterSaleManagement.typeLabel')">
            {{ currentAfterSale.afterSaleTypeDesc || formatType(currentAfterSale.afterSaleType) }}
          </el-descriptions-item>
          <el-descriptions-item  :label="t('afterSaleManagement.statusLabel')">
            <el-tag :type="getStatusType(currentAfterSale.afterSaleStatus)">
              {{ currentAfterSale.afterSaleStatusDesc || formatStatus(currentAfterSale.afterSaleStatus) }}
            </el-tag>
          </el-descriptions-item>
          <el-descriptions-item  :label="t('afterSaleManagement.applyTime')">
            {{ currentAfterSale.applyTime ? formatDateTime(currentAfterSale.applyTime) : '-' }}
          </el-descriptions-item>
          <el-descriptions-item  :label="t('afterSaleManagement.applyReason')" :span="2">
            {{ currentAfterSale.applyReason || '-' }}
          </el-descriptions-item>
          <el-descriptions-item v-if="currentAfterSale.rejectReason"  :label="t('afterSaleManagement.rejectReason')" :span="2">
            {{ currentAfterSale.rejectReason }}
          </el-descriptions-item>
          <el-descriptions-item v-if="currentAfterSale.processTime"  :label="t('afterSaleManagement.processTime')" :span="2">
            {{ formatDateTime(currentAfterSale.processTime) }}
          </el-descriptions-item>
          <el-descriptions-item v-if="currentAfterSale.remark"  :label="t('afterSaleManagement.remark')" :span="2">
            {{ currentAfterSale.remark }}
          </el-descriptions-item>
        </el-descriptions>

        <el-form v-if="!detailMode" :model="processForm" label-width="120px" style="margin-top: 20px">
          <el-form-item  :label="t('afterSaleManagement.processAction')">
            <el-radio-group v-model="processForm.status">
              <el-radio :value="3">{{ t('afterSaleManagement.approve') }}</el-radio>
              <el-radio :value="4">{{ t('afterSaleManagement.reject') }}</el-radio>
              <el-radio :value="5">{{ t('afterSaleManagement.complete') }}</el-radio>
            </el-radio-group>
          </el-form-item>
          <el-form-item v-if="processForm.status === 4"  :label="t('afterSaleManagement.rejectReason')">
            <el-input v-model="processForm.rejectReason" type="textarea" :rows="3"  :placeholder="t('afterSaleManagement.enterRejectReason')" />
          </el-form-item>
          <el-form-item  :label="t('afterSaleManagement.remark')">
            <el-input v-model="processForm.remark" type="textarea" :rows="3"  :placeholder="t('afterSaleManagement.enterRemark')" />
          </el-form-item>
        </el-form>
      </div>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('afterSaleManagement.close') }}</el-button>
        <el-button v-if="!detailMode" type="primary" :loading="dialogLoading" @click="handleSubmitProcess">
          {{ t('afterSaleManagement.submit') }}
        </el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.after-sale-container {
  padding: 20px;
}

.statistics-row {
  margin-bottom: 20px;
}

.stat-card {
  text-align: center;
}

.stat-card :deep(.el-card__body) {
  padding: 20px;
}

.stat-content .stat-value {
  font-size: 28px;
  font-weight: bold;
  color: #303133;
}

.stat-content .stat-label {
  font-size: 14px;
  color: #909399;
  margin-top: 8px;
}

.stat-pending :deep(.el-card__body) {
  background-color: #fdf6ec;
}

.stat-processing :deep(.el-card__body) {
  background-color: #ecf5ff;
}

.stat-refund :deep(.el-card__body) {
  background-color: #fef0f0;
}

.search-card {
  margin-bottom: 20px;
}

.table-card .toolbar {
  margin-bottom: 15px;
}

.table-card .toolbar .el-button {
  margin-right: 10px;
}
</style>
