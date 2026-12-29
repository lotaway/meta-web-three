<template>
  <div class="inventory-alert-container">
    <el-card class="filter-card">
      <el-form :inline="true" :model="queryParams" class="demo-form-inline">
        <el-form-item  :label="t('inventoryAlertPage.alertStatus')">
          <el-select v-model="queryParams.alertStatus"  :placeholder="t('inventoryAlertPage.selectStatus')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item  :label="t('inventoryAlertPage.alertLevel')">
          <el-select v-model="queryParams.alertLevel"  :placeholder="t('inventoryAlertPage.selectLevel')" clearable>
            <el-option v-for="item in levelOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleQuery">{{ t('common.query') }}</el-button>
          <el-button @click="resetQuery">{{ t('common.reset') }}</el-button>
          <el-button type="warning" @click="loadHighPriority">{{ t('inventoryAlertPage.highPriority') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card>
      <div class="stats-cards">
        <el-row :gutter="20">
          <el-col :xs="24" :sm="12" :md="6">
            <div class="stat-card pending">
              <div class="stat-value">{{ stats.pending }}</div>
              <div class="stat-label">{{ t('inventoryAlertPage.pending') }}</div>
            </div>
          </el-col>
          <el-col :xs="24" :sm="12" :md="6">
            <div class="stat-card notified">
              <div class="stat-value">{{ stats.highPriority }}</div>
              <div class="stat-label">{{ t('inventoryAlertPage.highPriority') }}</div>
            </div>
          </el-col>
          <el-col :xs="24" :sm="12" :md="6">
            <div class="stat-card resolved">
              <div class="stat-value">{{ stats.resolved }}</div>
              <div class="stat-label">{{ t('inventoryAlertPage.resolved') }}</div>
            </div>
          </el-col>
          <el-col :xs="24" :sm="12" :md="6">
            <div class="stat-card critical">
              <div class="stat-value">{{ stats.ignored }}</div>
              <div class="stat-label">{{ t('inventoryAlertPage.ignored') }}</div>
            </div>
          </el-col>
        </el-row>
      </div>

      <el-table v-loading="listLoading" :data="alertList" border style="width: 100%; margin-top: 20px">
        <el-table-column prop="id" :label="t('common.id')" width="80" />
        <el-table-column prop="productName" :label="t('inventoryAlertPage.productName')" width="180" />
        <el-table-column prop="skuCode" :label="t('inventoryAlertPage.skuCode')" width="120" />
        <el-table-column prop="warehouseName" :label="t('inventoryAlertPage.warehouse')" width="120" />
        <el-table-column :label="t('inventoryAlertPage.stockInfo')" width="150">
          <template #default="{ row }">
            <span :class="{ 'stock-warning': row.currentStock < row.threshold }">
              {{ row.currentStock }} / {{ row.threshold }}
            </span>
          </template>
        </el-table-column>
        <el-table-column prop="alertLevel" :label="t('inventoryAlertPage.alertLevel')" width="100">
          <template #default="{ row }">
            <el-tag :type="getLevelTagType(row.alertLevel)">
              {{ getLevelLabel(row.alertLevel) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="alertStatus" :label="t('inventoryAlertPage.alertStatus')" width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusTagType(row.alertStatus)">
              {{ getStatusLabel(row.alertStatus) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="alertMessage" :label="t('inventoryAlertPage.message')" min-width="200" />
        <el-table-column prop="alertTime" :label="t('inventoryAlertPage.alertTime')" width="180" />
        <el-table-column :label="t('common.actions')" fixed="right" width="200">
          <template #default="{ row }">
            <el-button
              v-if="row.alertStatus === 0 || row.alertStatus === 1"
              type="success"
              link
              @click="handleResolve(row as InventoryAlert)" :loading="processingAlertId === row.id"
            >
              {{ t('inventoryAlertPage.resolve') }}
            </el-button>
            <el-button
              v-if="row.alertStatus === 0 || row.alertStatus === 1"
              type="info"
              link
              @click="handleIgnore(row as InventoryAlert)" :loading="processingAlertId === row.id"
            >
              {{ t('inventoryAlertPage.ignore') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-pagination v-model:current-page="queryParams.pageNum" v-model:page-size="queryParams.pageSize" :page-sizes="[10, 20, 50, 100]" :total="total" layout="total, sizes, prev, pager, next, jumper" @current-change="handlePageChange" @size-change="handlePageSizeChange" />
    </el-card>

    <el-dialog v-model="resolveDialogVisible"  :title="t('inventoryAlertPage.resolveTitle')" width="min(400px, calc(100vw - 32px))">
      <el-form :model="resolveForm" label-width="100px">
        <el-form-item  :label="t('inventoryAlertPage.alertId')">
          <el-input :value="resolveForm.alertId" disabled />
        </el-form-item>
        <el-form-item  :label="t('inventoryAlertPage.remark')">
          <el-input v-model="resolveForm.remark" type="textarea" :rows="3" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="resolveDialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="resolveLoading" @click="submitResolve">{{ t('common.confirm') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { ref, reactive, onMounted, onBeforeUnmount, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { useI18n } from 'vue-i18n'
import {
  getInventoryAlertListAPI,
  getHighPriorityAlertsAPI,
  getInventoryAlertStatisticsAPI,
  resolveInventoryAlertAPI,
  ignoreInventoryAlertAPI,
  type InventoryAlert,
  type InventoryAlertQueryParam
} from '@/apis/inventoryAlert'

const { t } = useI18n()
const queryParams = reactive<InventoryAlertQueryParam>({ pageNum: 1, pageSize: 10, alertStatus: undefined, alertLevel: undefined })

const alertList = ref<InventoryAlert[]>([])
const total = ref(0)
const listLoading = ref(false)
let disposed = false
let listRequestId = 0
const resolveDialogVisible = ref(false)
const resolveLoading = ref(false)
const processingAlertId = ref<number | null>(null)

const resolveForm = reactive({
  alertId: 0,
  remark: ''
})

const stats = reactive({ pending: 0, highPriority: 0, resolved: 0, ignored: 0 })

const statusOptions = computed(() => [
  { label: t('inventoryAlertPage.statusPending'), value: 0 },
  { label: t('inventoryAlertPage.statusNotified'), value: 1 },
  { label: t('inventoryAlertPage.statusResolved'), value: 2 },
  { label: t('inventoryAlertPage.statusIgnored'), value: 3 }
])

const levelOptions = computed(() => [
  { label: t('inventoryAlertPage.levelLow'), value: 1 },
  { label: t('inventoryAlertPage.levelMedium'), value: 2 },
  { label: t('inventoryAlertPage.levelHigh'), value: 3 },
  { label: t('inventoryAlertPage.levelCritical'), value: 4 }
])

const getStatusLabel = (status: number) => statusOptions.value.find(item => item.value === status)?.label || t('inventoryAlertPage.statusUnknown')
const getLevelLabel = (level: number) => levelOptions.value.find(item => item.value === level)?.label || t('inventoryAlertPage.levelUnknown')

const getLevelTagType = (level: number): 'success' | 'warning' | 'danger' | 'info' => {
  const levelMap: Record<number, 'success' | 'warning' | 'danger' | 'info'> = {
    1: 'info',
    2: 'warning',
    3: 'danger',
    4: 'danger'
  }
  return levelMap[level] || 'info'
}

const getStatusTagType = (status: number): 'success' | 'warning' | 'danger' | 'info' => {
  const statusMap: Record<number, 'success' | 'warning' | 'danger' | 'info'> = {
    0: 'warning',
    1: 'danger',
    2: 'success',
    3: 'info'
  }
  return statusMap[status] || 'info'
}

const loadStatistics = async () => {
  try {
    const response = await getInventoryAlertStatisticsAPI()
    if (disposed) return
    stats.pending = response.data.pending || 0
    stats.highPriority = response.data.highPriority || 0
    stats.resolved = response.data.resolved || 0
    stats.ignored = response.data.ignored || 0
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to load inventory alert statistics:', error)
    ElMessage.error(t('inventoryAlertPage.loadStatisticsFailed'))
  }
}

const loadAlertList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  listLoading.value = true
  const params = { ...queryParams }
  try {
    const response = await getInventoryAlertListAPI(params)
    if (!disposed && requestId === listRequestId) {
      alertList.value = response.data?.list || []
      total.value = response.data?.total || 0
    }
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) {
      console.error('Failed to load inventory alerts:', error)
      ElMessage.error(t('inventoryAlertPage.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

const handleQuery = () => {
  queryParams.pageNum = 1
  loadAlertList()
}

const resetQuery = () => {
  queryParams.alertStatus = undefined
  queryParams.alertLevel = undefined
  queryParams.pageNum = 1
  loadAlertList()
}

const loadHighPriority = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const response = await getHighPriorityAlertsAPI()
    if (!disposed && requestId === listRequestId) {
      alertList.value = response.data || []
      total.value = alertList.value.length
    }
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) {
      console.error('Failed to load high-priority inventory alerts:', error)
      ElMessage.error(t('inventoryAlertPage.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

const handleResolve = (row: InventoryAlert) => {
  if (!Number.isSafeInteger(row.id) || row.id <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  resolveForm.alertId = row.id
  resolveForm.remark = ''
  resolveDialogVisible.value = true
}

const refreshInventoryAlertData = () => Promise.all([loadAlertList(), loadStatistics()])
const isValidResolveAlertId = () => Number.isSafeInteger(resolveForm.alertId) && resolveForm.alertId > 0

const reportResolveFailure = (error: unknown) => {
  console.error('Failed to resolve inventory alert:', error)
  ElMessage.error(t('inventoryAlertPage.resolveFailed'))
}

const submitResolve = async () => {
  if (resolveLoading.value) return
  if (!isValidResolveAlertId()) return ElMessage.error(t('inventoryAlertPage.invalidAlertId'))
  resolveLoading.value = true
  processingAlertId.value = resolveForm.alertId
  try {
    await resolveInventoryAlertAPI(resolveForm.alertId, resolveForm.remark.trim())
    if (disposed) return
    ElMessage.success(t('inventoryAlertPage.resolveSuccess'))
    resolveDialogVisible.value = false
    await refreshInventoryAlertData()
  } catch (error: unknown) {
    if (!disposed) reportResolveFailure(error)
  } finally {
    if (!disposed) {
      resolveLoading.value = false
      processingAlertId.value = null
    }
  }
}

const confirmIgnoreAlert = () => ElMessageBox.confirm(t('inventoryAlertPage.ignoreConfirm'), t('common.warning'), {
  confirmButtonText: t('common.confirm'),
  cancelButtonText: t('common.cancel'),
  type: 'warning'
})

const handleIgnore = async (row: InventoryAlert) => {
  if (!Number.isSafeInteger(row.id) || row.id <= 0 || processingAlertId.value !== null) return
  processingAlertId.value = row.id
  try {
    await confirmIgnoreAlert()
    await ignoreInventoryAlertAPI(row.id)
    if (disposed) return
    ElMessage.success(t('inventoryAlertPage.ignoreSuccess'))
    await refreshInventoryAlertData()
  } catch (error: unknown) {
    if (disposed || error === 'cancel' || error === 'close') return
    console.error('Failed to ignore inventory alert:', error)
    ElMessage.error(t('inventoryAlertPage.ignoreFailed'))
  } finally {
    if (!disposed) processingAlertId.value = null
  }
}

const handlePageChange = (pageNum: number) => {
  queryParams.pageNum = pageNum
  loadAlertList()
}

const handlePageSizeChange = (pageSize: number) => {
  queryParams.pageSize = pageSize
  queryParams.pageNum = 1
  loadAlertList()
}

onMounted(() => {
  loadAlertList()
  loadStatistics()
})

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
})
</script>

<style scoped>
.inventory-alert-container {
  padding: 20px;
}

.filter-card {
  margin-bottom: 20px;
}

.stats-cards {
  margin-bottom: 10px;
}

.stat-card {
  padding: 20px;
  border-radius: 8px;
  text-align: center;
  color: #fff;
}

.stat-card.pending {
  background: linear-gradient(135deg, #f39c12, #f1c40f);
}

.stat-card.notified {
  background: linear-gradient(135deg, #e74c3c, #c0392b);
}

.stat-card.resolved {
  background: linear-gradient(135deg, #27ae60, #2ecc71);
}

.stat-card.critical {
  background: linear-gradient(135deg, #8e44ad, #9b59b6);
}

.stat-value {
  font-size: 32px;
  font-weight: bold;
}

.stat-label {
  font-size: 14px;
  margin-top: 5px;
}

.stock-warning {
  color: #e74c3c;
  font-weight: bold;
}
</style>
