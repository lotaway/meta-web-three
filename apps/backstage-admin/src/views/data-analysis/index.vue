<script setup lang="ts">
import { onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { useI18n } from 'vue-i18n'
import { Search, Refresh } from '@element-plus/icons-vue'
import {
  getInventoryOverviewAPI,
  getLowStockProductsAPI,
  getOverstockProductsAPI,
  getCategorySalesAPI,
  type InventoryOverviewDTO,
  type InventoryAnalysisDTO,
  type CategorySalesDTO
} from '@/apis/dataAnalysis'

const { t } = useI18n()
const overviewLoading = ref(false)
const lowStockLoading = ref(false)
const overstockLoading = ref(false)
const categorySalesLoading = ref(false)
const statistics = ref<InventoryOverviewDTO>({
  totalProducts: 0,
  totalStock: 0,
  lowStockCount: 0,
  overstockCount: 0,
  avgTurnoverRate: 0,
  alerts: []
})

const query = reactive({
  startDate: '',
  endDate: ''
})

const lowStockList = ref<InventoryAnalysisDTO[]>([])
const overstockList = ref<InventoryAnalysisDTO[]>([])
const categorySalesList = ref<CategorySalesDTO[]>([])
const activeTab = ref('inventory')
let disposed = false
let overviewRequest = 0
let lowStockRequest = 0
let overstockRequest = 0
let categorySalesRequest = 0

const toDateString = (date: Date) => {
  const year = date.getFullYear()
  const month = String(date.getMonth() + 1).padStart(2, '0')
  const day = String(date.getDate()).padStart(2, '0')
  return `${year}-${month}-${day}`
}

const getStatistics = async () => {
  const requestId = ++overviewRequest
  overviewLoading.value = true
  try {
    const response = await getInventoryOverviewAPI()
    if (!disposed && requestId === overviewRequest && response.data) statistics.value = response.data
  } catch (error: unknown) {
    if (!disposed && requestId === overviewRequest) {
      console.error('Failed to load inventory overview:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed && requestId === overviewRequest) overviewLoading.value = false
  }
}

const getLowStockList = async () => {
  const requestId = ++lowStockRequest
  lowStockLoading.value = true
  try {
    const response = await getLowStockProductsAPI()
    if (!disposed && requestId === lowStockRequest) lowStockList.value = response.data ?? []
  } catch (error: unknown) {
    if (!disposed && requestId === lowStockRequest) {
      console.error('Failed to load low-stock products:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed && requestId === lowStockRequest) lowStockLoading.value = false
  }
}

const getOverstockList = async () => {
  const requestId = ++overstockRequest
  overstockLoading.value = true
  try {
    const response = await getOverstockProductsAPI()
    if (!disposed && requestId === overstockRequest) overstockList.value = response.data ?? []
  } catch (error: unknown) {
    if (!disposed && requestId === overstockRequest) {
      console.error('Failed to load overstock products:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed && requestId === overstockRequest) overstockLoading.value = false
  }
}

const getCategorySalesRange = () => {
  const startDate = query.startDate || toDateString(new Date(new Date().getFullYear(), new Date().getMonth(), 1))
  const endDate = query.endDate || toDateString(new Date())
  return startDate <= endDate ? { startDate, endDate } : null
}

const getCategorySales = async () => {
  const range = getCategorySalesRange()
  if (!range) return ElMessage.warning(t('dataAnalysisPage.invalidDateRange'))
  const requestId = ++categorySalesRequest
  categorySalesLoading.value = true
  try {
    const response = await getCategorySalesAPI(range.startDate, range.endDate)
    if (!disposed && requestId === categorySalesRequest) categorySalesList.value = response.data ?? []
  } catch (error: unknown) {
    if (!disposed && requestId === categorySalesRequest) {
      console.error('Failed to load category sales:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed && requestId === categorySalesRequest) categorySalesLoading.value = false
  }
}

const handleRefresh = () => {
  if (activeTab.value === 'inventory') {
    getStatistics()
    getLowStockList()
    getOverstockList()
  } else if (activeTab.value === 'lowStock') {
    getLowStockList()
  } else if (activeTab.value === 'overstock') {
    getOverstockList()
  } else {
    getCategorySales()
  }
}

const handleTabChange = (tab: string | number) => {
  activeTab.value = String(tab)
  if (activeTab.value === 'inventory') {
    getStatistics()
    getLowStockList()
    getOverstockList()
  } else if (activeTab.value === 'lowStock') {
    getLowStockList()
  } else if (activeTab.value === 'overstock') {
    getOverstockList()
  } else if (activeTab.value === 'sales') {
    getCategorySales()
  }
}

onMounted(() => {
  getStatistics()
  getLowStockList()
  getOverstockList()
})

onBeforeUnmount(() => {
  disposed = true
  overviewRequest++
  lowStockRequest++
  overstockRequest++
  categorySalesRequest++
})
</script>

<template>
  <div class="data-analysis-container">
    <el-row :gutter="20" class="statistics-row">
      <el-col :xs="24" :sm="12" :md="6">
        <el-card v-loading="overviewLoading" shadow="hover" class="statistics-card">
          <div class="statistics-label">{{ t('dataAnalysisPage.totalProducts') }}</div>
          <div class="statistics-value">{{ statistics.totalProducts }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card v-loading="overviewLoading" shadow="hover" class="statistics-card">
          <div class="statistics-label">{{ t('dataAnalysisPage.totalStock') }}</div>
          <div class="statistics-value">{{ statistics.totalStock }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card v-loading="overviewLoading" shadow="hover" class="statistics-card">
          <div class="statistics-label warning">{{ t('dataAnalysisPage.lowStock') }}</div>
          <div class="statistics-value warning">{{ statistics.lowStockCount }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card v-loading="overviewLoading" shadow="hover" class="statistics-card">
          <div class="statistics-label danger">{{ t('dataAnalysisPage.overstock') }}</div>
          <div class="statistics-value danger">{{ statistics.overstockCount }}</div>
        </el-card>
      </el-col>
    </el-row>

    <el-card shadow="never" class="query-card">
      <el-form :inline="true" :model="query" class="query-form">
        <el-form-item :label="t('dataAnalysisPage.dateRange')">
          <el-date-picker
            v-model="query.startDate"
            type="date"
            :placeholder="t('dataAnalysisPage.startDate')"
            value-format="YYYY-MM-DD"
            style="width: 150px"
          />
          <span class="date-separator">-</span>
          <el-date-picker
            v-model="query.endDate"
            type="date"
            :placeholder="t('dataAnalysisPage.endDate')"
            value-format="YYYY-MM-DD"
            style="width: 150px"
          />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="getCategorySales">
            {{ t('dataAnalysisPage.search') }}
          </el-button>
          <el-button :icon="Refresh" @click="handleRefresh">
            {{ t('dataAnalysisPage.refresh') }}
          </el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card shadow="never" class="table-card">
      <el-tabs v-model="activeTab" @tab-change="handleTabChange">
        <el-tab-pane :label="t('dataAnalysisPage.inventoryOverview')" name="inventory">
          <el-row :gutter="20">
            <el-col :xs="24" :md="12">
              <div class="section-title">{{ t('dataAnalysisPage.lowStockProducts') }}</div>
              <el-table v-loading="lowStockLoading" :data="lowStockList" stripe max-height="400">
                <el-table-column prop="productId" :label="t('dataAnalysisPage.productId')" width="120" />
                <el-table-column prop="productName" :label="t('dataAnalysisPage.productName')" min-width="150" show-overflow-tooltip />
                <el-table-column prop="currentStock" :label="t('dataAnalysisPage.currentStock')" width="110" />
                <el-table-column prop="safetyStock" :label="t('dataAnalysisPage.safetyStock')" width="110" />
                <el-table-column prop="stockStatus" :label="t('dataAnalysisPage.status')" width="120" />
              </el-table>
            </el-col>
            <el-col :xs="24" :md="12">
              <div class="section-title">{{ t('dataAnalysisPage.overstockProducts') }}</div>
              <el-table v-loading="overstockLoading" :data="overstockList" stripe max-height="400">
                <el-table-column prop="productId" :label="t('dataAnalysisPage.productId')" width="120" />
                <el-table-column prop="productName" :label="t('dataAnalysisPage.productName')" min-width="150" show-overflow-tooltip />
                <el-table-column prop="currentStock" :label="t('dataAnalysisPage.currentStock')" width="110" />
                <el-table-column prop="reorderPoint" :label="t('dataAnalysisPage.reorderPoint')" width="110" />
                <el-table-column prop="stockStatus" :label="t('dataAnalysisPage.status')" width="120" />
              </el-table>
            </el-col>
          </el-row>
        </el-tab-pane>

        <el-tab-pane :label="t('dataAnalysisPage.lowStock')" name="lowStock">
          <el-table v-loading="lowStockLoading" :data="lowStockList" stripe>
            <el-table-column prop="productId" :label="t('dataAnalysisPage.productId')" width="120" />
            <el-table-column prop="productName" :label="t('dataAnalysisPage.productName')" min-width="150" show-overflow-tooltip />
            <el-table-column prop="currentStock" :label="t('dataAnalysisPage.currentStock')" width="110" />
            <el-table-column prop="safetyStock" :label="t('dataAnalysisPage.safetyStock')" width="110" />
            <el-table-column prop="turnoverRate" :label="t('dataAnalysisPage.turnoverRate')" width="120" />
            <el-table-column prop="stockDays" :label="t('dataAnalysisPage.stockDays')" width="110" />
            <el-table-column prop="stockStatus" :label="t('dataAnalysisPage.status')" width="120" />
          </el-table>
        </el-tab-pane>

        <el-tab-pane :label="t('dataAnalysisPage.overstock')" name="overstock">
          <el-table v-loading="overstockLoading" :data="overstockList" stripe>
            <el-table-column prop="productId" :label="t('dataAnalysisPage.productId')" width="120" />
            <el-table-column prop="productName" :label="t('dataAnalysisPage.productName')" min-width="150" show-overflow-tooltip />
            <el-table-column prop="currentStock" :label="t('dataAnalysisPage.currentStock')" width="110" />
            <el-table-column prop="reorderPoint" :label="t('dataAnalysisPage.reorderPoint')" width="110" />
            <el-table-column prop="turnoverRate" :label="t('dataAnalysisPage.turnoverRate')" width="120" />
            <el-table-column prop="stockDays" :label="t('dataAnalysisPage.stockDays')" width="110" />
            <el-table-column prop="stockStatus" :label="t('dataAnalysisPage.status')" width="120" />
          </el-table>
        </el-tab-pane>

        <el-tab-pane :label="t('dataAnalysisPage.categorySales')" name="sales">
          <el-table v-loading="categorySalesLoading" :data="categorySalesList" stripe>
            <el-table-column prop="category" :label="t('dataAnalysisPage.category')" min-width="150" />
            <el-table-column prop="salesAmount" :label="t('dataAnalysisPage.salesAmount')" width="150" />
            <el-table-column prop="orderCount" :label="t('dataAnalysisPage.orderCount')" width="130" />
            <el-table-column prop="proportion" :label="t('dataAnalysisPage.proportion')" width="130">
              <template #default="{ row }">{{ row.proportion.toFixed(2) }}%</template>
            </el-table-column>
          </el-table>
        </el-tab-pane>
      </el-tabs>
    </el-card>
  </div>
</template>

<style scoped>
.data-analysis-container {
  padding: 20px;
  min-width: 0;
}

.statistics-row {
  row-gap: 16px;
  margin-bottom: 20px;
}

.statistics-card {
  text-align: center;
}

.statistics-label {
  margin-bottom: 8px;
  color: var(--el-text-color-secondary);
  font-size: 14px;
}

.statistics-value {
  font-size: 28px;
  font-weight: 600;
}

.statistics-value.warning,
.statistics-label.warning {
  color: var(--el-color-warning);
}

.statistics-value.danger,
.statistics-label.danger {
  color: var(--el-color-danger);
}

.query-card,
.table-card {
  margin-bottom: 20px;
}

.query-form :deep(.el-form-item) {
  margin-bottom: 0;
}

.date-separator {
  margin: 0 10px;
}

.section-title {
  margin-bottom: 10px;
  color: var(--el-text-color-primary);
  font-size: 16px;
  font-weight: 600;
}

@media (max-width: 640px) {
  .data-analysis-container {
    padding: 12px;
  }

  .query-form :deep(.el-form-item) {
    width: 100%;
    margin-bottom: 12px;
  }

  .query-form :deep(.el-date-editor) {
    max-width: calc(50% - 12px);
  }
}
</style>
