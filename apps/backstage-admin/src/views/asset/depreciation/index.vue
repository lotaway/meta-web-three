<script setup lang="ts">
import { ref, onMounted, reactive, computed } from 'vue'
import { ElMessage } from 'element-plus'
import {
  generateDepreciation,
  listDepreciationByPeriod,
  getDepreciationStatistics,
  type FixedAssetDepreciation,
  type DepreciationStatistics
} from '@/apis/asset'
import { useI18n } from 'vue-i18n'

const { t, locale } = useI18n()

const loading = ref(false)
const statsLoading = ref(false)
const generateDialogVisible = ref(false)

const statistics = ref<DepreciationStatistics>({
  totalDepreciationAmount: 0,
  totalAccumulatedDepreciation: 0,
  periodDistribution: []
})

const depreciationList = ref<FixedAssetDepreciation[]>([])
const currentPage = ref(1)
const pageSize = ref(10)
const total = computed(() => depreciationList.value.length)
const paginatedDepreciationList = computed(() => {
  const start = (currentPage.value - 1) * pageSize.value
  return depreciationList.value.slice(start, start + pageSize.value)
})

const searchParams = reactive({ period: '' })

const generateForm = reactive({
  depreciationMethod: 'STRAIGHT_LINE',
  depreciationPeriod: ''
})

const depreciationMethodOptions = computed(() => [
  { value: 'STRAIGHT_LINE', label: t('assetDepreciation.methods.straightLine') },
  { value: 'DOUBLE_DECLINING', label: t('assetDepreciation.methods.doubleDeclining') },
  { value: 'SUM_OF_YEARS', label: t('assetDepreciation.methods.sumOfYears') }
])

const formatMoney = (value: number | undefined | null) => {
  if (value === undefined || value === null) return '0.00'
  const formatLocale = locale.value === 'zh-CN' ? 'zh-CN' : 'en-US'
  return new Intl.NumberFormat(formatLocale, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  }).format(value)
}

const formatDate = (date: string) => date ? date.split('T')[0] : '-'

const getMethodLabel = (method: string) =>
  depreciationMethodOptions.value.find(option => option.value === method)?.label || method

const statusLabels = computed<Record<string, string>>(() => ({
  PENDING: t('assetDepreciation.statuses.pending'),
  POSTED: t('assetDepreciation.statuses.posted'),
  CANCELLED: t('assetDepreciation.statuses.cancelled')
}))

const getStatusLabel = (status: string) => statusLabels.value[status] || status

const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
  const map: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    PENDING: 'warning',
    POSTED: 'success',
    CANCELLED: 'info'
  }
  return map[status] || 'info'
}

const loadStatistics = async () => {
  statsLoading.value = true
  try {
    const period = searchParams.period || new Date().toISOString().slice(0, 7)
    const response = await getDepreciationStatistics(period)
    statistics.value = response.data || statistics.value
  } catch (error) {
    console.error('Failed to load depreciation statistics', error)
    ElMessage.error(t('assetDepreciation.loadStatisticsFailed'))
  } finally {
    statsLoading.value = false
  }
}

const loadData = async () => {
  loading.value = true
  try {
    const period = searchParams.period || new Date().toISOString().slice(0, 7)
    const response = await listDepreciationByPeriod(period)
    depreciationList.value = response.data || []
    currentPage.value = Math.min(currentPage.value, Math.max(1, Math.ceil(total.value / pageSize.value)))
  } catch (error) {
    console.error('Failed to load depreciation list', error)
    ElMessage.error(t('assetDepreciation.loadListFailed'))
  } finally {
    loading.value = false
  }
}

const handleSearch = () => {
  currentPage.value = 1
  void Promise.all([loadData(), loadStatistics()])
}

const handleReset = () => {
  searchParams.period = ''
  currentPage.value = 1
  void Promise.all([loadData(), loadStatistics()])
}

const handlePageChange = (page: number) => {
  currentPage.value = page
}

const handleSizeChange = (size: number) => {
  pageSize.value = size
  currentPage.value = 1
}

const handleGenerate = () => {
  generateForm.depreciationPeriod = new Date().toISOString().slice(0, 7)
  generateDialogVisible.value = true
}

const submitGenerate = async () => {
  try {
    await generateDepreciation(generateForm)
    ElMessage.success(t('assetDepreciation.generateSuccess'))
    generateDialogVisible.value = false
    await Promise.all([loadData(), loadStatistics()])
  } catch (error) {
    console.error('Failed to generate depreciation', error)
    ElMessage.error(t('assetDepreciation.generateFailed'))
  }
}

onMounted(() => {
  searchParams.period = new Date().toISOString().slice(0, 7)
  void Promise.all([loadData(), loadStatistics()])
})
</script>

<template>
  <div class="depreciation-container">

    <el-row :gutter="20" class="stats-row">
      <el-col :span="12">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">Total Depreciation Amount</div>
            <div class="stat-value">¥{{ formatMoney(statistics.totalDepreciationAmount) }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="12">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">Total Accumulated Depreciation</div>
            <div class="stat-value">¥{{ formatMoney(statistics.totalAccumulatedDepreciation) }}</div>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <el-card class="search-card">
      <el-form :model="searchParams" inline>
        <el-form-item label="Period">
          <el-date-picker
            v-model="searchParams.period"
            type="month"
            placeholder="Select period"
            value-format="YYYY-MM"
            @change="handleSearch"
          />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleSearch">Search</el-button>
          <el-button @click="handleReset">Reset</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <div class="table-header">
        <el-button type="primary" @click="handleGenerate">Generate Depreciation</el-button>
      </div>

      <el-table :data="depreciationList" v-loading="loading" stripe>
        <el-table-column prop="assetCode" label="Asset Code" width="120" />
        <el-table-column prop="assetName" label="Asset Name" min-width="150" />
        <el-table-column prop="depreciationPeriod" label="Period" width="100" />
        <el-table-column prop="depreciationMethod" label="Method" width="150">
          <template #default="{ row }">
            {{ getMethodLabel(row.depreciationMethod) }}
          </template>
        </el-table-column>
        <el-table-column prop="originalValue" label="Original Value" width="130" align="right">
          <template #default="{ row }">
            ¥{{ formatMoney(row.originalValue) }}
          </template>
        </el-table-column>
        <el-table-column prop="depreciationAmount" label="Depreciation" width="130" align="right">
          <template #default="{ row }">
            ¥{{ formatMoney(row.depreciationAmount) }}
          </template>
        </el-table-column>
        <el-table-column prop="accumulatedDepreciation" label="Accumulated" width="130" align="right">
          <template #default="{ row }">
            ¥{{ formatMoney(row.accumulatedDepreciation) }}
          </template>
        </el-table-column>
        <el-table-column prop="netBookValue" label="Net Book Value" width="130" align="right">
          <template #default="{ row }">
            ¥{{ formatMoney(row.netBookValue) }}
          </template>
        </el-table-column>
        <el-table-column prop="status" label="Status" width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">{{ getStatusLabel(row.status) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="depreciationDate" label="Depreciation Date" width="120">
          <template #default="{ row }">
            {{ formatDate(row.depreciationDate) }}
          </template>
        </el-table-column>
      </el-table>

      <el-pagination
        v-model:current-page="currentPage"
        v-model:page-size="pageSize"
        :total="total"
        :page-sizes="[10, 20, 50, 100]"
        layout="total, sizes, prev, pager, next, jumper"
        @current-change="handlePageChange"
        @size-change="handleSizeChange"
        class="pagination"
      />
    </el-card>

    <el-dialog v-model="generateDialogVisible" title="Generate Depreciation" width="500px" destroy-on-close>
      <el-form :model="generateForm" label-width="140px">
        <el-form-item label="Depreciation Method">
          <el-select v-model="generateForm.depreciationMethod" placeholder="Select method" style="width: 100%">
            <el-option v-for="item in depreciationMethodOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item label="Depreciation Period">
          <el-date-picker
            v-model="generateForm.depreciationPeriod"
            type="month"
            placeholder="Select period"
            value-format="YYYY-MM"
            style="width: 100%"
          />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="generateDialogVisible = false">Cancel</el-button>
        <el-button type="primary" @click="submitGenerate">Generate</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.depreciation-container {
  padding: 20px;
}

.stats-row {
  margin-bottom: 20px;
}

.stat-card {
  text-align: center;
}

.stat-content {
  padding: 10px;
}

.stat-label {
  font-size: 14px;
  color: #909399;
  margin-bottom: 8px;
}

.stat-value {
  font-size: 24px;
  font-weight: bold;
  color: #303133;
}

.search-card {
  margin-bottom: 20px;
}

.table-card {
  margin-bottom: 20px;
}

.table-header {
  margin-bottom: 15px;
}

.pagination {
  margin-top: 20px;
  justify-content: flex-end;
}
</style>
