<template>
  <div class="bi-sales">
    <div class="page-header">
      <h2>{{ t('bi.salesAnalysis') }}</h2>
      <el-date-picker v-model="dateRange" type="daterange"
        :start-placeholder="t('bi.startDate')" :end-placeholder="t('bi.endDate')"
        value-format="YYYY-MM-DD" @change="loadData" />
    </div>

    <el-row :gutter="20" class="stat-cards">
      <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ formatMoney(totalAmount) }}</div><div class="stat-label">{{ t('bi.totalRevenue') }}</div></div></el-card></el-col>
      <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ totalOrders }}</div><div class="stat-label">{{ t('bi.totalOrders') }}</div></div></el-card></el-col>
    </el-row>

    <el-card v-loading="loading">
      <template #header><span>{{ t('bi.salesTrend') }}</span></template>
      <el-table :data="trendRows" stripe :empty-text="t('bi.noData')">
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
          <el-table :data="regionRows" stripe size="small" max-height="300" :empty-text="t('bi.noData')">
            <el-table-column prop="region" :label="t('bi.region')" />
            <el-table-column prop="salesAmount" :label="t('bi.salesAmount')" width="120"><template #default="{ row }">{{ formatMoney(row.salesAmount) }}</template></el-table-column>
            <el-table-column prop="orderCount" :label="t('bi.orderCount')" width="80" />
          </el-table>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import { getLocale, t } from '@/locales'
import { ElMessage } from 'element-plus'
import { getErrorMessage } from '@/utils/errorBoundary'
import { getSalesTrend, getCategoryDistribution, getRegionalComparison } from '@/apis/bi'
import type { CategoryDistribution, OlapRow } from '@/apis/bi'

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
const trendRows = ref<{ date: string; amount: number; orderCount: number }[]>([])
const categoryList = ref<CategoryDistribution[]>([])
const regionRows = ref<{ region: string; salesAmount: number; orderCount: number }[]>([])

const totalAmount = computed(() => trendRows.value.reduce((s, r) => s + r.amount, 0))
const totalOrders = computed(() => trendRows.value.reduce((s, r) => s + r.orderCount, 0))

const formatMoney = (v: number) => new Intl.NumberFormat(getLocale(), { minimumFractionDigits: 2 }).format(v || 0)

async function loadSalesTrend(range: [string, string], requestId: number) {
  try {
    const response = await getSalesTrend(range[0], range[1])
    if (disposed || requestId !== loadRequestId) return
    const trend = response.data
    trendRows.value = trend.dates?.map((date, index) => ({
      date,
      amount: trend.amounts?.[index] || 0,
      orderCount: trend.orderCounts?.[index] || 0,
    })) || []
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) {
      console.error('Failed to load sales trend:', error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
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
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

async function loadRegionalData(range: [string, string], requestId: number) {
  try {
    const response = await getRegionalComparison(range[0], range[1])
    if (disposed || requestId !== loadRequestId) return
    regionRows.value = response.data.rows.map((row: OlapRow) => ({
      region: typeof row.region === 'string' ? row.region : typeof row.dimension === 'string' ? row.dimension : '-',
      salesAmount: typeof row.total_amount_sum === 'number' ? row.total_amount_sum : 0,
      orderCount: typeof row.count === 'number' ? row.count : 0,
    }))
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) {
      console.error('Failed to load regional comparison:', error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

const getDateRange = (): [string, string] | null => {
  const range = dateRange.value
  if (!range?.[0] || !range[1]) return null
  return [range[0], range[1]]
}

const clearData = () => {
  trendRows.value = []
  categoryList.value = []
  regionRows.value = []
}

async function loadData() {
  const range = getDateRange()
  const requestId = ++loadRequestId
  if (!range) {
    clearData()
    loading.value = false
    return
  }
  loading.value = true
  try {
    await Promise.all([
      loadSalesTrend(range, requestId),
      loadCategoryData(range, requestId),
      loadRegionalData(range, requestId),
    ])
  } finally {
    if (!disposed && requestId === loadRequestId) loading.value = false
  }
}

onMounted(loadData)

onBeforeUnmount(() => {
  disposed = true
  loadRequestId += 1
})
</script>

<style scoped>
.bi-sales { padding: 20px; }
.page-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
.page-header h2 { margin: 0; }
.stat-cards { margin-bottom: 20px; }
.stat-card { text-align: center; padding: 10px 0; }
.stat-value { font-size: 28px; font-weight: 700; color: #409EFF; }
.stat-label { font-size: 14px; color: #909399; margin-top: 8px; }
.section-row { margin-top: 20px; }
</style>
