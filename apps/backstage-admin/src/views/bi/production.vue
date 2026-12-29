<template>
  <div class="bi-production">
    <div class="page-header">
      <h2>{{ t('bi.productionAnalysis') }}</h2>
      <el-date-picker v-model="dateRange" type="daterange"
        :start-placeholder="t('bi.startDate')" :end-placeholder="t('bi.endDate')"
        value-format="YYYY-MM-DD" @change="loadData" />
    </div>

    <div v-loading="loading" class="stat-cards-wrapper">
    <el-row :gutter="20" class="stat-cards">
      <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ formatPercent(summaryYield) }}</div><div class="stat-label">{{ t('bi.yieldRate') }}</div></div></el-card></el-col>
      <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ totalOutput }}</div><div class="stat-label">{{ t('bi.productionOutput') }}</div></div></el-card></el-col>
      <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ totalDefects }}</div><div class="stat-label">{{ t('bi.defectCount') }}</div></div></el-card></el-col>
    </el-row>
    </div>

    <el-card class="section-card" v-loading="loading">
      <template #header><span>{{ t('bi.yieldRate') }}</span></template>
      <el-table :data="yieldRows" stripe size="small" :empty-text="t('bi.noData')">
        <el-table-column prop="period" :label="t('bi.dateRange')" />
        <el-table-column prop="yieldRate" :label="t('bi.yieldRate')" width="120"><template #default="{ row }">{{ formatPercent(row.yieldRate) }}</template></el-table-column>
        <el-table-column prop="totalProduced" :label="t('bi.productionOutput')" width="120" />
        <el-table-column prop="defective" :label="t('bi.defectCount')" width="100" />
      </el-table>
    </el-card>

    <el-card v-loading="loading" class="section-card">
      <template #header><span>{{ t('bi.oee') }}</span></template>
      <el-table :data="oeeRows" stripe size="small" :empty-text="t('bi.noData')">
        <el-table-column prop="period" :label="t('bi.dateRange')" />
        <el-table-column prop="availability" :label="t('bi.availability')" width="120"><template #default="{ row }">{{ formatPercent(row.availability) }}</template></el-table-column>
        <el-table-column prop="performance" :label="t('bi.performance')" width="120"><template #default="{ row }">{{ formatPercent(row.performance) }}</template></el-table-column>
        <el-table-column prop="quality" :label="t('bi.quality')" width="120"><template #default="{ row }">{{ formatPercent(row.quality) }}</template></el-table-column>
        <el-table-column prop="oee" :label="t('bi.oee')" width="120"><template #default="{ row }">{{ formatPercent(row.oee) }}</template></el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import { t } from '@/locales'
import { ElMessage } from 'element-plus'
import { getErrorMessage } from '@/utils/errorBoundary'
import { getProductionAnalytics, getYieldRate, getOeeAnalysis } from '@/apis/bi'
import type { YieldRate, OeeAnalysis } from '@/apis/bi'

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
const yieldRows = ref<YieldRate[]>([])
const oeeRows = ref<OeeAnalysis[]>([])
const productionMeta = ref({ totalOutput: 0, defectCount: 0, yieldRate: 0 })

const summaryYield = computed(() => productionMeta.value.yieldRate)
const totalOutput = computed(() => productionMeta.value.totalOutput)
const totalDefects = computed(() => productionMeta.value.defectCount)

const formatPercent = (v: number) => (v * 100).toFixed(2) + '%'

async function loadProductionMeta(range: [string, string], requestId: number) {
  try {
    const response = await getProductionAnalytics(range[0], range[1])
    if (disposed || requestId !== loadRequestId) return
    const data = response.data
    productionMeta.value = {
      totalOutput: data.totalOutput || 0,
      defectCount: data.defectCount || 0,
      yieldRate: data.yieldRate ?? 0,
    }
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) {
      console.error('Failed to load production summary:', error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

async function loadYield(requestId: number) {
  try {
    const response = await getYieldRate()
    if (!disposed && requestId === loadRequestId) yieldRows.value = response.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) {
      console.error('Failed to load yield analysis:', error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

async function loadOee(requestId: number) {
  try {
    const response = await getOeeAnalysis()
    if (!disposed && requestId === loadRequestId) oeeRows.value = response.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) {
      console.error('Failed to load OEE analysis:', error)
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
  productionMeta.value = { totalOutput: 0, defectCount: 0, yieldRate: 0 }
  yieldRows.value = []
  oeeRows.value = []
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
      loadProductionMeta(range, requestId),
      loadYield(requestId),
      loadOee(requestId),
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
.bi-production { padding: 20px; }
.page-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
.page-header h2 { margin: 0; }
.stat-cards-wrapper { margin-bottom: 20px; min-height: 120px; }
.stat-card { text-align: center; padding: 10px 0; }
.stat-value { font-size: 28px; font-weight: 700; color: #409EFF; }
.stat-label { font-size: 14px; color: #909399; margin-top: 8px; }
.section-card { margin-bottom: 20px; }
</style>
