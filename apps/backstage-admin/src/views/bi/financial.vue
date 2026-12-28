<template>
  <div class="bi-financial">
    <div class="page-header">
      <h2>{{ t('bi.financialAnalysis') }}</h2>
    </div>

    <el-row :gutter="20" class="stat-cards">
      <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ formatMoney(financialData.totalRevenue) }}</div><div class="stat-label">{{ t('bi.revenue') }}</div></div></el-card></el-col>
      <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ financialData.orderCount }}</div><div class="stat-label">{{ t('bi.totalOrders') }}</div></div></el-card></el-col>
      <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ formatMoney(financialData.netProfit) }}</div><div class="stat-label">{{ t('bi.netProfit') }}</div></div></el-card></el-col>
      <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-card"><div class="stat-value">{{ formatPercent(grossMargin) }}</div><div class="stat-label">{{ t('bi.grossMargin') }}</div></div></el-card></el-col>
    </el-row>

    <el-card v-loading="loading">
      <template #header><span>{{ t('bi.financialSummary') }}</span></template>
      <el-table :data="summaryRows" stripe :empty-text="t('bi.noData')">
        <el-table-column prop="metric" :label="t('bi.metric')" width="120" />
        <el-table-column prop="value" :label="t('bi.value')"><template #default="{ row }">{{ row.value }}</template></el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { t } from '@/locales'
import { ElMessage } from 'element-plus'
import { getErrorMessage } from '@/utils/errorBoundary'
import { getFinancialSummary } from '@/apis/bi'
import type { FinancialSummary } from '@/apis/bi'

const loading = ref(false)
const financialData = ref<FinancialSummary>({ totalRevenue: 0, totalCost: 0, grossProfit: 0, netProfit: 0, orderCount: 0 })

const grossMargin = computed(() => financialData.value.totalRevenue ? financialData.value.grossProfit / financialData.value.totalRevenue : 0)

const summaryRows = computed(() => [
  { metric: t('bi.revenue'), value: formatMoney(financialData.value.totalRevenue) },
  { metric: t('bi.totalOrders'), value: financialData.value.orderCount.toString() },
  { metric: t('bi.netProfit'), value: formatMoney(financialData.value.netProfit) },
  { metric: t('bi.grossMargin'), value: formatPercent(grossMargin.value) },
])

const formatMoney = (v: number) => new Intl.NumberFormat('zh-CN', { minimumFractionDigits: 2 }).format(v || 0)
const formatPercent = (v: number) => (v * 100).toFixed(2) + '%'

async function loadData() {
  loading.value = true
  try {
    const res = await getFinancialSummary('', '')
    const d = res.data
    financialData.value = {
      totalRevenue: d.totalRevenue || 0,
      totalCost: d.totalCost || 0,
      grossProfit: d.grossProfit || 0,
      netProfit: d.netProfit || 0,
      orderCount: d.orderCount || 0,
    }
  } catch (error: unknown) { console.error(error); ElMessage.error(getErrorMessage(error, t('message.operationFailed'))) }
  loading.value = false
}

onMounted(loadData)
</script>

<style scoped>
.bi-financial { padding: 20px; }
.page-header { margin-bottom: 20px; }
.page-header h2 { margin: 0; }
.stat-cards { margin-bottom: 20px; }
.stat-card { text-align: center; padding: 10px 0; }
.stat-value { font-size: 28px; font-weight: 700; color: #409EFF; }
.stat-label { font-size: 14px; color: #909399; margin-top: 8px; }
</style>
