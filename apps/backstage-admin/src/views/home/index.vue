<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage } from 'element-plus'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { LineChart } from 'echarts/charts'
import { GridComponent, TooltipComponent, LegendComponent } from 'echarts/components'
import VChart from 'vue-echarts'
import {
  getDailySalesAPI,
  getInventoryOverviewAPI,
  getRealTimeDashboardAPI,
  getSalesTrendAPI,
  getUserPortraitAPI,
  type InventoryOverviewDTO,
  type RealTimeDashboardDTO,
  type SalesStatisticsDTO,
  type UserPortraitDTO
} from '@/apis/dataAnalysis'
import img_home_order from '@/assets/images/home_order.png'
import img_home_today_amount from '@/assets/images/home_today_amount.png'
import img_home_yesterday_amount from '@/assets/images/home_yesterday_amount.png'

use([CanvasRenderer, LineChart, GridComponent, TooltipComponent, LegendComponent])

const { t, locale } = useI18n()
const dashboard = ref<RealTimeDashboardDTO | null>(null)
const inventory = ref<InventoryOverviewDTO | null>(null)
const userPortrait = ref<UserPortraitDTO | null>(null)
const yesterdaySales = ref<number | null>(null)
const lineChartData = ref<SalesStatisticsDTO[]>([])
const dashboardLoading = ref(false)
const chartLoading = ref(false)
let active = true
let salesTrendRequest = 0

const toDateString = (date: Date) => {
  const year = date.getFullYear()
  const month = String(date.getMonth() + 1).padStart(2, '0')
  const day = String(date.getDate()).padStart(2, '0')
  return `${year}-${month}-${day}`
}

const addDays = (date: Date, days: number) => {
  const result = new Date(date)
  result.setDate(result.getDate() + days)
  return result
}

const today = new Date()
const datePickerRange = ref<Date[]>([addDays(today, -6), today])

const formatAmount = (value: number | null | undefined) => {
  if (value == null || !Number.isFinite(Number(value))) return '—'
  return new Intl.NumberFormat(locale.value, { maximumFractionDigits: 2 }).format(Number(value))
}

const getDashboardDateRange = () => {
  const today = new Date()
  return {
    today: toDateString(today),
    yesterday: toDateString(addDays(today, -1)),
    monthStart: toDateString(new Date(today.getFullYear(), today.getMonth(), 1))
  }
}

const fetchDashboardResults = (dates: ReturnType<typeof getDashboardDateRange>) => Promise.allSettled([
  getRealTimeDashboardAPI(),
  getInventoryOverviewAPI(),
  getUserPortraitAPI(dates.monthStart, dates.today),
  getDailySalesAPI(dates.yesterday)
])

const applyDashboardResults = (results: Awaited<ReturnType<typeof fetchDashboardResults>>) => {
  if (results[0].status === 'fulfilled') dashboard.value = results[0].value.data
  if (results[1].status === 'fulfilled') inventory.value = results[1].value.data
  if (results[2].status === 'fulfilled') userPortrait.value = results[2].value.data
  if (results[3].status === 'fulfilled') yesterdaySales.value = results[3].value.data?.totalAmount ?? null
  if (results.some(result => result.status === 'rejected')) ElMessage.error(t('home.loadFailed'))
}

const loadDashboard = async () => {
  dashboardLoading.value = true
  const results = await fetchDashboardResults(getDashboardDateRange())
  if (!active) return
  applyDashboardResults(results)
  dashboardLoading.value = false
}

const loadSalesTrend = async () => {
  if (datePickerRange.value.length !== 2) return
  const [start, end] = datePickerRange.value
  if (!start || !end) return

  const requestId = ++salesTrendRequest
  chartLoading.value = true
  try {
    const response = await getSalesTrendAPI(toDateString(start), toDateString(end))
    if (active && requestId === salesTrendRequest) lineChartData.value = response.data?.trendList ?? []
  } catch {
    if (active && requestId === salesTrendRequest) {
      lineChartData.value = []
      ElMessage.error(t('home.loadFailed'))
    }
  } finally {
    if (active && requestId === salesTrendRequest) chartLoading.value = false
  }
}

const shortcuts = computed(() => [
  {
    text: t('home.lastWeek'),
    value: () => {
      const end = new Date()
      return [addDays(end, -6), end]
    }
  },
  {
    text: t('home.lastMonth'),
    value: () => {
      const end = new Date()
      return [addDays(end, -29), end]
    }
  }
])

const handleDatePickerRangeChange = () => loadSalesTrend()

const buildChartSeries = () => [
  {
    name: t('home.todayOrders'),
    type: 'line',
    smooth: true,
    data: lineChartData.value.map(item => item.orderCount)
  },
  {
    name: t('home.todaySales'),
    type: 'line',
    yAxisIndex: 1,
    smooth: true,
    data: lineChartData.value.map(item => item.totalAmount)
  }
]

const buildChartOption = () => ({
  tooltip: { trigger: 'axis' },
  legend: { data: [t('home.todayOrders'), t('home.todaySales')] },
  grid: { left: '3%', right: '4%', bottom: '3%', containLabel: true },
  xAxis: { type: 'category', boundaryGap: false, data: lineChartData.value.map(item => item.date) },
  yAxis: [
    { type: 'value', name: t('home.todayOrders') },
    { type: 'value', name: t('home.todaySales'), position: 'right' }
  ],
  series: buildChartSeries()
})

const chartOption = computed(buildChartOption)

onMounted(() => {
  loadDashboard()
  loadSalesTrend()
})

onBeforeUnmount(() => {
  active = false
  salesTrendRequest++
})
</script>

<template>
  <div class="app-container" v-loading="dashboardLoading">
    <el-row :gutter="20" class="summary-grid">
      <el-col :xs="24" :sm="12" :md="8">
        <el-card shadow="never" class="summary-card">
          <img :src="img_home_order" alt="" class="summary-icon">
          <div>
            <div class="summary-title">{{ t('home.todayOrders') }}</div>
            <div class="summary-value">{{ dashboard ? formatAmount(dashboard.todayOrders) : '—' }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="8">
        <el-card shadow="never" class="summary-card">
          <img :src="img_home_today_amount" alt="" class="summary-icon">
          <div>
            <div class="summary-title">{{ t('home.todaySales') }}</div>
            <div class="summary-value">{{ dashboard ? formatAmount(dashboard.todaySales) : '—' }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="8">
        <el-card shadow="never" class="summary-card">
          <img :src="img_home_yesterday_amount" alt="" class="summary-icon">
          <div>
            <div class="summary-title">{{ t('home.yesterdaySales') }}</div>
            <div class="summary-value">{{ formatAmount(yesterdaySales) }}</div>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <el-card shadow="never" class="section-card">
      <template #header>{{ t('home.pendingTasks') }}</template>
      <el-row :gutter="16">
        <el-col :xs="24" :sm="8">
          <div class="metric-item">
            <span>{{ t('home.pendingOrders') }}</span>
            <strong>{{ formatAmount(dashboard?.pendingOrders) }}</strong>
          </div>
        </el-col>
        <el-col :xs="24" :sm="8">
          <div class="metric-item">
            <span>{{ t('home.pendingPayments') }}</span>
            <strong>{{ formatAmount(dashboard?.pendingPayments) }}</strong>
          </div>
        </el-col>
        <el-col :xs="24" :sm="8">
          <div class="metric-item">
            <span>{{ t('home.lowStockAlerts') }}</span>
            <strong>{{ formatAmount(dashboard?.lowStockAlerts) }}</strong>
          </div>
        </el-col>
      </el-row>
    </el-card>

    <el-row :gutter="20" class="overview-grid">
      <el-col :xs="24" :lg="12">
        <el-card shadow="never" class="section-card">
          <template #header>{{ t('home.productOverview') }}</template>
          <el-row :gutter="12">
            <el-col :span="12" class="overview-item">
              <strong>{{ formatAmount(inventory?.totalProducts) }}</strong>
              <span>{{ t('home.allProducts') }}</span>
            </el-col>
            <el-col :span="12" class="overview-item">
              <strong>{{ formatAmount(inventory?.lowStockCount) }}</strong>
              <span>{{ t('home.lowStock') }}</span>
            </el-col>
            <el-col :span="12" class="overview-item">
              <strong>{{ formatAmount(inventory?.overstockCount) }}</strong>
              <span>{{ t('home.overstock') }}</span>
            </el-col>
            <el-col :span="12" class="overview-item">
              <strong>{{ formatAmount(inventory?.totalStock) }}</strong>
              <span>{{ t('home.totalStock') }}</span>
            </el-col>
          </el-row>
        </el-card>
      </el-col>
      <el-col :xs="24" :lg="12">
        <el-card shadow="never" class="section-card">
          <template #header>{{ t('home.userOverview') }}</template>
          <el-row :gutter="12">
            <el-col :span="12" class="overview-item">
              <strong>{{ formatAmount(userPortrait?.totalUsers) }}</strong>
              <span>{{ t('home.totalMembers') }}</span>
            </el-col>
            <el-col :span="12" class="overview-item">
              <strong>{{ formatAmount(userPortrait?.newUsers) }}</strong>
              <span>{{ t('home.monthNew') }}</span>
            </el-col>
            <el-col :span="12" class="overview-item">
              <strong>{{ formatAmount(userPortrait?.activeUsers) }}</strong>
              <span>{{ t('home.activeUsers') }}</span>
            </el-col>
            <el-col :span="12" class="overview-item">
              <strong>{{ formatAmount(userPortrait?.avgAge) }}</strong>
              <span>{{ t('home.averageAge') }}</span>
            </el-col>
          </el-row>
        </el-card>
      </el-col>
    </el-row>

    <el-card shadow="never" class="section-card statistics-card">
      <template #header>
        <div class="statistics-header">
          <span>{{ t('home.orderStats') }}</span>
          <el-date-picker
            v-model="datePickerRange"
            type="daterange"
            size="small"
            unlink-panels
            :clearable="false"
            :range-separator="t('common.to')"
            :start-placeholder="t('common.startDate')"
            :end-placeholder="t('common.endDate')"
            :shortcuts="shortcuts"
            @change="handleDatePickerRangeChange"
          />
        </div>
      </template>
      <div v-loading="chartLoading" class="chart-container">
        <v-chart v-if="lineChartData.length" :option="chartOption" autoresize />
        <el-empty v-else :description="t('home.noData')" />
      </div>
    </el-card>
  </div>
</template>

<style scoped>
.app-container {
  display: flex;
  flex-direction: column;
  gap: 20px;
  padding: 24px;
  min-width: 0;
}

.summary-grid,
.overview-grid {
  row-gap: 16px;
}

.summary-card {
  height: 100%;
}

.summary-card :deep(.el-card__body) {
  display: flex;
  align-items: center;
  gap: 16px;
}

.summary-icon {
  width: 48px;
  height: 48px;
  object-fit: contain;
  flex: 0 0 auto;
}

.summary-title {
  color: var(--el-text-color-secondary);
  font-size: 14px;
}

.summary-value {
  margin-top: 8px;
  color: var(--el-text-color-primary);
  font-size: 24px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.section-card {
  min-width: 0;
}

.metric-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  min-height: 56px;
  padding: 12px 4px;
  border-bottom: 1px solid var(--el-border-color-lighter);
}

.metric-item strong,
.overview-item strong {
  color: var(--el-color-primary);
  font-size: 20px;
  overflow-wrap: anywhere;
}

.overview-item {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 16px 8px;
  text-align: center;
}

.overview-item span {
  color: var(--el-text-color-secondary);
}

.statistics-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
}

.chart-container {
  height: 360px;
  min-width: 0;
}

@media (max-width: 640px) {
  .app-container {
    padding: 12px;
  }

  .chart-container {
    height: 280px;
  }

  .statistics-header :deep(.el-date-editor) {
    width: 100%;
  }
}
</style>
