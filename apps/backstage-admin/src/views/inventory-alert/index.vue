<script setup lang="ts">
import { ref, onMounted, reactive, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Refresh } from '@element-plus/icons-vue'
import {
  getInventoryAlertListAPI,
  getInventoryAlertStatisticsAPI,
  resolveInventoryAlertAPI,
  ignoreInventoryAlertAPI,
  type InventoryAlert,
  type InventoryAlertQueryParam,
  type InventoryAlertStatistics
} from '@/apis/inventoryAlert'
import { DEFAULT_PAGE_SIZE, PAGE_SIZE_OPTIONS } from '@/constants'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const loading = ref(false)
const statistics = ref<InventoryAlertStatistics>({
  total: 0,
  pending: 0,
  highPriority: 0,
  resolved: 0,
  ignored: 0
})

const query = reactive<InventoryAlertQueryParam>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  productId: undefined,
  productName: '',
  alertStatus: undefined,
  alertLevel: undefined,
  startDate: '',
  endDate: ''
})

const alertList = ref<InventoryAlert[]>([])
const total = ref(0)

const alertStatusOptions = computed(() => [
  { label: t('inventoryAlertPage.statusPending'), value: 1 },
  { label: t('inventoryAlertPage.statusNotified'), value: 2 },
  { label: t('inventoryAlertPage.statusProcessing'), value: 3 },
  { label: t('inventoryAlertPage.statusResolved'), value: 4 },
  { label: t('inventoryAlertPage.statusIgnored'), value: 5 }
])

const alertLevelOptions = computed(() => [
  { label: t('inventoryAlertPage.levelLow'), value: 1 },
  { label: t('inventoryAlertPage.levelMedium'), value: 2 },
  { label: t('inventoryAlertPage.levelHigh'), value: 3 },
  { label: t('inventoryAlertPage.levelCritical'), value: 4 }
])

const getAlertLevelTagType = (level: number): 'info' | 'warning' | 'danger' | 'success' => {
  const map: Record<number, 'info' | 'warning' | 'danger' | 'success'> = {
    1: 'info',
    2: 'warning',
    3: 'danger',
    4: 'success'
  }
  return map[level] || 'info'
}

const getAlertStatusTagType = (status: number): 'info' | 'warning' | 'danger' | 'success' | 'primary' => {
  const map: Record<number, 'info' | 'warning' | 'danger' | 'success' | 'primary'> = {
    1: 'warning',
    2: 'primary',
    3: 'info',
    4: 'success',
    5: 'info'
  }
  return map[status] || 'info'
}

const getAlertLevelText = (level: number): string => {
  const map: Record<number, string> = {
    1: t('inventoryAlertPage.levelLow'),
    2: t('inventoryAlertPage.levelMedium'),
    3: t('inventoryAlertPage.levelHigh'),
    4: t('inventoryAlertPage.levelCritical')
  }
  return map[level] || t('inventoryAlertPage.unknown')
}

const getAlertStatusText = (status: number): string => {
  const map: Record<number, string> = {
    1: t('inventoryAlertPage.statusPending'),
    2: t('inventoryAlertPage.statusNotified'),
    3: t('inventoryAlertPage.statusProcessing'),
    4: t('inventoryAlertPage.statusResolved'),
    5: t('inventoryAlertPage.statusIgnored')
  }
  return map[status] || t('inventoryAlertPage.unknown')
}

const getList = async () => {
  loading.value = true
  try {
    const res = await getInventoryAlertListAPI(query)
    if (res.data) {
      alertList.value = res.data.list || []
      total.value = res.data.total || 0
    }
  } catch (error: unknown) {
    console.error('Failed to load alert list:', error)
    ElMessage.error(t('inventoryAlertPage.loadFailed'))
  } finally {
    loading.value = false
  }
}

const getStatistics = async () => {
  try {
    const res = await getInventoryAlertStatisticsAPI()
    if (res.data) {
      statistics.value = res.data
    }
  } catch (error: unknown) {
    console.error('Failed to load statistics:', error)
    ElMessage.error(t('inventoryAlertPage.loadStatisticsFailed'))
  }
}

const handleSearch = () => {
  query.pageNum = 1
  getList()
}

const handleReset = () => {
  query.pageNum = 1
  query.productId = undefined
  query.productName = ''
  query.alertStatus = undefined
  query.alertLevel = undefined
  query.startDate = ''
  query.endDate = ''
  getList()
}

const handlePageChange = (page: number) => {
  query.pageNum = page
  getList()
}

const handleSizeChange = (size: number) => {
  query.pageSize = size
  query.pageNum = 1
  getList()
}

const handleRefresh = () => {
  getList()
  getStatistics()
}

const confirmAlertAction = (message: string, title: string) => ElMessageBox.confirm(
  message,
  title,
  {
    confirmButtonText: t('inventoryAlertPage.confirm'),
    cancelButtonText: t('inventoryAlertPage.cancel'),
    type: 'warning'
  }
)

const handleResolve = async (row: InventoryAlert) => {
  try {
    await confirmAlertAction(t('inventoryAlertPage.resolveConfirm'), t('inventoryAlertPage.confirm'))
    await resolveInventoryAlertAPI(row.id)
    ElMessage.success(t('inventoryAlertPage.resolveSuccess'))
    await Promise.all([getList(), getStatistics()])
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to resolve alert:', error)
      ElMessage.error(t('inventoryAlertPage.resolveFailed'))
    }
  }
}

const handleIgnore = async (row: InventoryAlert) => {
  try {
    await confirmAlertAction(t('inventoryAlertPage.ignoreConfirm'), t('inventoryAlertPage.confirm'))
    await ignoreInventoryAlertAPI(row.id)
    ElMessage.success(t('inventoryAlertPage.ignoreSuccess'))
    await Promise.all([getList(), getStatistics()])
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to ignore alert:', error)
      ElMessage.error(t('inventoryAlertPage.ignoreFailed'))
    }
  }
}

onMounted(() => {
  getList()
  getStatistics()
})
</script>

<template>
  <div class="inventory-alert-container">
    <el-card class="statistics-card">
      <el-row :gutter="20">
        <el-col :xs="12" :sm="8" :span="4">
          <div class="stat-item">
            <div class="stat-value">{{ statistics.total }}</div>
            <div class="stat-label">{{ t('inventoryAlertPage.total') }}</div>
          </div>
        </el-col>
        <el-col :xs="12" :sm="8" :span="4">
          <div class="stat-item stat-pending">
            <div class="stat-value">{{ statistics.pending }}</div>
            <div class="stat-label">{{ t('inventoryAlertPage.pending') }}</div>
          </div>
        </el-col>
        <el-col :xs="12" :sm="8" :span="4">
          <div class="stat-item stat-high">
            <div class="stat-value">{{ statistics.highPriority }}</div>
            <div class="stat-label">{{ t('inventoryAlertPage.highPriority') }}</div>
          </div>
        </el-col>
        <el-col :xs="12" :sm="8" :span="4">
          <div class="stat-item stat-resolved">
            <div class="stat-value">{{ statistics.resolved }}</div>
            <div class="stat-label">{{ t('inventoryAlertPage.resolved') }}</div>
          </div>
        </el-col>
        <el-col :xs="12" :sm="8" :span="4">
          <div class="stat-item stat-ignored">
            <div class="stat-value">{{ statistics.ignored }}</div>
            <div class="stat-label">{{ t('inventoryAlertPage.ignored') }}</div>
          </div>
        </el-col>
      </el-row>
    </el-card>

    <el-card class="filter-card">
      <el-form :inline="true" :model="query" class="filter-form">
        <el-form-item :label="t('inventoryAlertPage.productName')">
          <el-input v-model="query.productName"  :placeholder="t('inventoryAlertPage.productName')" clearable style="width: 160px" />
        </el-form-item>
        <el-form-item :label="t('inventoryAlertPage.alertStatus')">
          <el-select v-model="query.alertStatus"  :placeholder="t('inventoryAlertPage.selectStatus')" clearable style="width: 140px">
            <el-option v-for="item in alertStatusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('inventoryAlertPage.alertLevel')">
          <el-select v-model="query.alertLevel"  :placeholder="t('inventoryAlertPage.selectLevel')" clearable style="width: 140px">
            <el-option v-for="item in alertLevelOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('inventoryAlertPage.search') }}</el-button>
          <el-button :icon="Refresh" @click="handleReset">{{ t('inventoryAlertPage.reset') }}</el-button>
          <el-button :icon="Refresh" @click="handleRefresh">{{ t('inventoryAlertPage.refresh') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="loading" :data="alertList" border style="width: 100%">
        <el-table-column prop="id"  :label="t('inventoryAlertPage.id')" width="80" />
        <el-table-column prop="productName"  :label="t('inventoryAlertPage.productName')" min-width="150" />
        <el-table-column prop="currentStock"  :label="t('inventoryAlertPage.currentStock')" width="120">
          <template #default="{ row }">
            <span :class="{ 'stock-warning': row.currentStock < row.threshold }">{{ row.currentStock }}</span>
          </template>
        </el-table-column>
        <el-table-column prop="threshold"  :label="t('inventoryAlertPage.threshold')" width="100" />
        <el-table-column prop="alertLevel"  :label="t('inventoryAlertPage.level')" width="100">
          <template #default="{ row }">
            <el-tag :type="getAlertLevelTagType(row.alertLevel)">{{ getAlertLevelText(row.alertLevel) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="alertStatus"  :label="t('inventoryAlertPage.status')" width="110">
          <template #default="{ row }">
            <el-tag :type="getAlertStatusTagType(row.alertStatus)">{{ getAlertStatusText(row.alertStatus) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="alertMessage"  :label="t('inventoryAlertPage.message')" min-width="180" show-overflow-tooltip />
        <el-table-column prop="alertTime"  :label="t('inventoryAlertPage.alertTime')" width="170" />
        <el-table-column  :label="t('inventoryAlertPage.actions')" width="180" fixed="right">
          <template #default="{ row }">
            <el-button
              v-if="row.alertStatus !== 4 && row.alertStatus !== 5"
              type="success"
              link
              @click="handleResolve(row as InventoryAlert)"
            >
              {{ t('inventoryAlertPage.resolve') }}
            </el-button>
            <el-button
              v-if="row.alertStatus !== 4 && row.alertStatus !== 5"
              type="info"
              link
              @click="handleIgnore(row as InventoryAlert)"
            >
              {{ t('inventoryAlertPage.ignore') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>

      <div class="pagination-container">
        <el-pagination
          v-model:current-page="query.pageNum"
          v-model:page-size="query.pageSize"
          :page-sizes="PAGE_SIZE_OPTIONS"
          :total="total"
          layout="total, sizes, prev, pager, next, jumper"
          @size-change="handleSizeChange"
          @current-change="handlePageChange"
        />
      </div>
    </el-card>
  </div>
</template>

<style scoped>
.inventory-alert-container {
  padding: 20px;
}

.statistics-card {
  margin-bottom: 20px;
}

.stat-item {
  text-align: center;
  padding: 10px;
}

.stat-value {
  font-size: 28px;
  font-weight: bold;
  color: #303133;
}

.stat-label {
  font-size: 14px;
  color: #909399;
  margin-top: 5px;
}

.stat-pending .stat-value {
  color: #e6a23c;
}

.stat-high .stat-value {
  color: #f56c6c;
}

.stat-resolved .stat-value {
  color: #67c23a;
}

.stat-ignored .stat-value {
  color: #909399;
}

.filter-card {
  margin-bottom: 20px;
}

.filter-form {
  margin-bottom: 0;
}

.table-card {
  min-height: 400px;
}

.pagination-container {
  margin-top: 20px;
  display: flex;
  justify-content: flex-end;
}

.stock-warning {
  color: #f56c6c;
  font-weight: bold;
}
</style>