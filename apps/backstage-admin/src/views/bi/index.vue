<template>
  <div class="bi-dashboard">
    <div class="page-header">
      <h2>{{ t('bi.title') }}</h2>
      <el-date-picker
        v-model="dateRange"
        type="daterange"
        :start-placeholder="t('bi.startDate')"
        :end-placeholder="t('bi.endDate')"
        value-format="YYYY-MM-DD"
        @change="loadAll"
      />
    </div>

    <el-tabs v-model="activeTab">

      <el-tab-pane :label="t('bi.salesAnalysis')" name="sales">
        <el-row :gutter="20" class="stat-cards">
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ formatMoney(salesRevenue) }}</div><div class="stat-label">{{ t('bi.totalRevenue') }}</div></div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ formatMoney(salesCost) }}</div><div class="stat-label">{{ t('bi.totalCost') }}</div></div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ formatMoney(salesProfit) }}</div><div class="stat-label">{{ t('bi.grossProfit') }}</div></div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ salesOrders }}</div><div class="stat-label">{{ t('bi.totalOrders') }}</div></div></el-card></el-col>
        </el-row>
        <el-card class="section-card" v-loading="loading">
          <template #header><span>{{ t('bi.salesTrend') }}</span></template>
          <el-table :data="salesTrendRows" stripe size="small" :empty-text="t('bi.noData')">
            <el-table-column prop="date" :label="t('bi.date')" width="120" />
            <el-table-column prop="amount" :label="t('bi.salesAmount')" width="150"><template #default="{ row }">{{ formatMoney(row.amount) }}</template></el-table-column>
            <el-table-column prop="orderCount" :label="t('bi.orderCount')" width="100" />
          </el-table>
        </el-card>
        <el-row :gutter="20" class="section-row">
          <el-col :xs="24" :sm="12">
            <el-card v-loading="loading">
              <template #header><span>{{ t('bi.categoryDistribution') }}</span></template>
              <el-table :data="categoryList" stripe size="small" max-height="300" :empty-text="t('bi.noData')">
                <el-table-column prop="categoryName" :label="t('bi.categoryName')" />
                <el-table-column prop="salesAmount" :label="t('bi.salesAmount')" width="120"><template #default="{ row }">{{ formatMoney(row.salesAmount) }}</template></el-table-column>
                <el-table-column prop="growthRate" :label="t('bi.growthRate')" width="80"><template #default="{ row }">{{ (row.growthRate * 100).toFixed(1) }}%</template></el-table-column>
              </el-table>
            </el-card>
          </el-col>
          <el-col :xs="24" :sm="12">
            <el-card v-loading="loading">
              <template #header><span>{{ t('bi.regionalComparison') }}</span></template>
              <el-table :data="regionList" stripe size="small" max-height="300" :empty-text="t('bi.noData')">
                <el-table-column prop="region" :label="t('bi.region')" />
                <el-table-column prop="salesAmount" :label="t('bi.salesAmount')" width="120"><template #default="{ row }">{{ formatMoney(row.salesAmount) }}</template></el-table-column>
                <el-table-column prop="orderCount" :label="t('bi.orderCount')" width="80" />
              </el-table>
            </el-card>
          </el-col>
        </el-row>
      </el-tab-pane>

      <el-tab-pane :label="t('bi.financialAnalysis')" name="financial">
        <el-row :gutter="20" class="stat-cards">
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ formatMoney(financialRevenue) }}</div><div class="stat-label">{{ t('bi.revenue') }}</div></div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ financialOrders }}</div><div class="stat-label">{{ t('bi.totalOrders') }}</div></div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ formatMoney(financialProfit) }}</div><div class="stat-label">{{ t('bi.netProfit') }}</div></div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ formatPercent(financialMargin) }}</div><div class="stat-label">{{ t('bi.grossMargin') }}</div></div></el-card></el-col>
        </el-row>
      </el-tab-pane>

      <el-tab-pane :label="t('bi.inventoryAnalysis')" name="inventory">
        <el-row :gutter="20" class="stat-cards">
          <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ inventoryTotalProducts }}</div><div class="stat-label">{{ t('bi.totalProducts') }}</div></div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ inventoryTotalQty }}</div><div class="stat-label">{{ t('bi.totalQuantity') }}</div></div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-card"><div class="stat-value warning">{{ inventoryLowStock }}</div><div class="stat-label">{{ t('bi.safetyStockAlert') }}</div></div></el-card></el-col>
        </el-row>
        <el-card class="section-card" v-loading="loading">
          <template #header><span>{{ t('bi.safetyStockAlert') }}</span></template>
          <el-table :data="safetyAlerts" stripe size="small" :empty-text="t('bi.noData')">
            <el-table-column prop="productName" :label="t('bi.productName')" />
            <el-table-column prop="warehouseName" :label="t('bi.warehouse')" />
            <el-table-column prop="quantity" :label="t('bi.currentStock')" width="100" />
            <el-table-column prop="minStock" :label="t('bi.safetyStock')" width="100" />
          </el-table>
        </el-card>
      </el-tab-pane>

      <el-tab-pane :label="t('bi.productionAnalysis')" name="production">
        <el-row :gutter="20" class="stat-cards">
          <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ formatPercent(productionYield) }}</div><div class="stat-label">{{ t('bi.yieldRate') }}</div></div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ productionOutput }}</div><div class="stat-label">{{ t('bi.productionOutput') }}</div></div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ productionDefects }}</div><div class="stat-label">{{ t('bi.defectCount') }}</div></div></el-card></el-col>
        </el-row>
      </el-tab-pane>
    </el-tabs>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, computed } from 'vue'
import { getLocale, t } from '@/locales'
import { ElMessage } from 'element-plus'
import {
  getSalesTrend, getCategoryDistribution, getRegionalComparison,
  getFinancialSummary, getSafetyStockAlerts, getProductionAnalytics, getSalesFunnel, getAbcAnalysis,
} from '@/apis/bi'
import type { CategoryDistribution, FinancialSummary, ProductionAnalyticsResponse, SafetyStockAlert, OlapRow } from '@/apis/bi'

const formatLocalDate = (date: Date) => {
  const year = date.getFullYear()
  const month = String(date.getMonth() + 1).padStart(2, '0')
  const day = String(date.getDate()).padStart(2, '0')
  return `${year}-${month}-${day}`
}

const defaultStart = formatLocalDate(new Date(new Date().getFullYear(), 0, 1))
const defaultEnd = formatLocalDate(new Date())

const dateRange = ref<string[] | null>([defaultStart, defaultEnd])
const loading = ref(false)
let disposed = false
let loadRequestId = 0
const activeTab = ref('sales')

const salesTrendRows = ref<{ date: string; amount: number; orderCount: number }[]>([])
const categoryList = ref<CategoryDistribution[]>([])
const regionList = ref<{ region: string; salesAmount: number; orderCount: number }[]>([])
const financialData = ref<FinancialSummary>({ totalRevenue: 0, totalCost: 0, grossProfit: 0, netProfit: 0, orderCount: 0 })
const inventoryOverview = ref({ totalProducts: 0, totalQuantity: 0 })
const safetyAlerts = ref<SafetyStockAlert[]>([])
const productionData = ref<ProductionAnalyticsResponse>({
  totalOutput: 0,
  defectCount: 0,
  yieldRate: 0,
  dailyData: [],
})

const salesRevenue = computed(() => salesTrendRows.value.reduce((s, r) => s + r.amount, 0))
const salesCost = computed(() => financialData.value.totalCost)
const salesProfit = computed(() => salesRevenue.value - salesCost.value)
const salesOrders = computed(() => salesTrendRows.value.reduce((s, r) => s + r.orderCount, 0))
const financialRevenue = computed(() => financialData.value.totalRevenue)
const financialOrders = computed(() => financialData.value.orderCount)
const financialProfit = computed(() => financialData.value.netProfit)
const financialMargin = computed(() => financialRevenue.value ? financialData.value.grossProfit / financialRevenue.value : 0)
const inventoryTotalProducts = computed(() => inventoryOverview.value.totalProducts)
const inventoryTotalQty = computed(() => inventoryOverview.value.totalQuantity)
const inventoryLowStock = computed(() => safetyAlerts.value.length)
const productionYield = computed(() => productionData.value.yieldRate)
const productionOutput = computed(() => productionData.value.totalOutput)
const productionDefects = computed(() => productionData.value.defectCount)

const formatMoney = (v: number | undefined | null) => {
  if (v == null) return '0.00'
  return new Intl.NumberFormat(getLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(v)
}

const formatPercent = (v: number | undefined | null) => {
  if (v == null) return '0.00%'
  return (v * 100).toFixed(2) + '%'
}

async function loadSalesTrendRow(range: [string, string], requestId: number) {
  try {
    const trendRes = await getSalesTrend(range[0], range[1])
    if (disposed || requestId !== loadRequestId) return
    const trend = trendRes.data
    salesTrendRows.value = trend.dates?.map((date, index) => ({
      date,
      amount: trend.amounts?.[index] || 0,
      orderCount: trend.orderCounts?.[index] || 0,
    })) || []
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) {
      console.error('Failed to load sales trend:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

async function loadCategoryData(range: [string, string], requestId: number) {
  try {
    const response = await getCategoryDistribution(range[0], range[1])
    if (!disposed && requestId === loadRequestId) categoryList.value = response.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) {
      console.error('Failed to load category distribution:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

async function loadRegionData(range: [string, string], requestId: number) {
  try {
    const response = await getRegionalComparison(range[0], range[1])
    if (disposed || requestId !== loadRequestId) return
    const rows = response.data.rows || []
    regionList.value = rows.map((row: OlapRow) => ({
      region: typeof row.region === 'string' ? row.region : typeof row.dimension === 'string' ? row.dimension : '-',
      salesAmount: typeof row.total_amount_sum === 'number' ? row.total_amount_sum : typeof row.totalAmount === 'number' ? row.totalAmount : 0,
      orderCount: typeof row.count === 'number' ? row.count : typeof row.orderCount === 'number' ? row.orderCount : 0,
    }))
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) {
      console.error('Failed to load regional comparison:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

async function loadFinancialData(range: [string, string], requestId: number) {
  try {
    const response = await getFinancialSummary(range[0], range[1])
    if (disposed || requestId !== loadRequestId) return
    const data = response.data
    financialData.value = {
      totalRevenue: data.totalRevenue || 0,
      totalCost: data.totalCost || 0,
      grossProfit: data.grossProfit || 0,
      netProfit: data.netProfit || 0,
      orderCount: data.orderCount || 0,
    }
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) {
      console.error('Failed to load financial data:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

async function loadInventoryData(requestId: number) {
  try {
    const [alertsResponse, inventoryResponse] = await Promise.all([
      getSafetyStockAlerts(),
      getAbcAnalysis(),
    ])
    if (disposed || requestId !== loadRequestId) return
    safetyAlerts.value = alertsResponse.data || []
    const rows = inventoryResponse.data.rows || []
    inventoryOverview.value = {
      totalProducts: rows.length,
      totalQuantity: rows.reduce((total, row: OlapRow) => total + (typeof row.quantity_sum === 'number' ? row.quantity_sum : 0), 0),
    }
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) {
      console.error('Failed to load inventory data:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

async function loadProductionData(range: [string, string], requestId: number) {
  try {
    const response = await getProductionAnalytics(range[0], range[1])
    if (disposed || requestId !== loadRequestId) return
    const data = response.data
    productionData.value = {
      totalOutput: data.totalOutput || 0,
      defectCount: data.defectCount || 0,
      yieldRate: data.yieldRate ?? 0,
      dailyData: data.dailyData || [],
    }
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) {
      console.error('Failed to load production data:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

async function loadAll() {
  const [startDate, endDate] = dateRange.value || []
  if (!startDate || !endDate) return
  const range: [string, string] = [startDate, endDate]
  const requestId = ++loadRequestId
  loading.value = true
  try {
    await Promise.all([
      loadSalesTrendRow([range[0], range[1]], requestId),
      loadCategoryData([range[0], range[1]], requestId),
      loadRegionData([range[0], range[1]], requestId),
      loadFinancialData([range[0], range[1]], requestId),
      loadInventoryData(requestId),
      loadProductionData([range[0], range[1]], requestId),
    ])
  } finally {
    if (!disposed && requestId === loadRequestId) loading.value = false
  }
}

onMounted(loadAll)

onBeforeUnmount(() => {
  disposed = true
  loadRequestId += 1
})
</script>

<style scoped>
.bi-dashboard { padding: 20px; }
.page-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
.page-header h2 { margin: 0; }
.stat-cards { margin-bottom: 20px; }
.stat-card { text-align: center; padding: 10px 0; }
.stat-value { font-size: 28px; font-weight: 700; color: #409EFF; }
.stat-value.warning { color: #E6A23C; }
.stat-label { font-size: 14px; color: #909399; margin-top: 8px; }
.section-card { margin-bottom: 20px; }
.section-row { margin-top: 20px; }
</style>
