<script setup lang="ts">
import { ref, onMounted, reactive } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { createCashFlowForecastAPI, createCashFlowForecastVersionAPI, getCashFlowForecastAPI, getCashFlowForecastVersionsAPI, listCashFlowForecastsAPI, deleteCashFlowForecastAPI } from '@/apis/cash'
import type { CashFlowForecast, CashFlowForecastPayload, ForecastItem, ForecastItemInput } from '@/apis/cash'
import { getLocale, t } from '@/locales'
import { Plus } from '@element-plus/icons-vue'

const list = ref<CashFlowForecast[]>([])
const listLoading = ref(true)
const dialogVisible = ref(false)
const detailVisible = ref(false)
const versionHistoryVisible = ref(false)
const versionHistory = ref<CashFlowForecast[]>([])
const editingSourceId = ref<number | null>(null)
const detailLoading = ref(false)
const selectedForecast = ref<CashFlowForecast | null>(null)
const saveLoading = ref(false)
const forecastForm = reactive({
  forecastDate: '',
  startDate: '',
  endDate: '',
  currency: 'CNY',
  openingBalance: 0,
  remark: '',
  items: [] as Array<{
    categoryCode: string
    categoryName: string
    flowDirection: 'INFLOW' | 'OUTFLOW'
    amount: number
    predictedDate: string
    description: string
    confidenceLevel: number
    remark: string
  }>
})

const getList = async () => {
  listLoading.value = true
  try {
    const response = await listCashFlowForecastsAPI()
    list.value = response.data || []
  } catch (error) {
    console.error('Failed to load forecast list:', error)
    ElMessage.error(t('cash.forecast.loadFailed'))
  } finally {
    listLoading.value = false
  }
}

const handleAdd = () => {
  editingSourceId.value = null
  Object.assign(forecastForm, {
    forecastDate: '',
    startDate: '',
    endDate: '',
    currency: 'CNY',
    openingBalance: 0,
    remark: '',
    items: []
  })
  dialogVisible.value = true
}

const toForecastItemInput = (item: ForecastItem): ForecastItemInput => ({
  categoryCode: item.categoryCode,
  categoryName: item.categoryName,
  flowDirection: item.flowDirection as 'INFLOW' | 'OUTFLOW',
  amount: item.amount,
  predictedDate: item.predictedDate,
  description: item.description || '',
  confidenceLevel: item.confidenceLevel ?? 100,
  remark: item.remark || ''
})

const populateForecastForm = (forecast: CashFlowForecast) => {
  editingSourceId.value = forecast.id
  Object.assign(forecastForm, {
    forecastDate: forecast.forecastDate,
    startDate: forecast.startDate,
    endDate: forecast.endDate,
    currency: forecast.currency,
    openingBalance: forecast.openingBalance,
    remark: forecast.remark || '',
    items: (forecast.items || []).map(toForecastItemInput)
  })
}

const handleCreateVersion = async (row: CashFlowForecast) => {
  detailLoading.value = true
  try {
    const response = await getCashFlowForecastAPI(row.id)
    populateForecastForm(response.data)
    dialogVisible.value = true
  } catch (error) {
    console.error('Failed to load forecast for versioning:', error)
    ElMessage.error(t('cash.forecast.detailFailed'))
  } finally {
    detailLoading.value = false
  }
}

const handleViewVersions = async (row: CashFlowForecast) => {
  try {
    const response = await getCashFlowForecastVersionsAPI(row.id)
    versionHistory.value = response.data || []
    versionHistoryVisible.value = true
  } catch (error) {
    console.error('Failed to load forecast versions:', error)
    ElMessage.error(t('cash.forecast.detailFailed'))
  }
}

const handleAddItem = () => {
  forecastForm.items.push({
    categoryCode: '',
    categoryName: '',
    flowDirection: 'INFLOW',
    amount: 0,
    predictedDate: '',
    description: '',
    confidenceLevel: 100,
    remark: ''
  })
}

const getForecastValidationError = (): string | null => {
  if (!forecastForm.forecastDate || !forecastForm.startDate || !forecastForm.endDate || forecastForm.startDate > forecastForm.endDate || forecastForm.openingBalance < 0) return t('cash.forecast.requiredFields')
  const invalidItem = forecastForm.items.some(item => !item.categoryCode.trim() || !item.categoryName.trim() || !item.predictedDate || item.amount < 0 || item.predictedDate < forecastForm.startDate || item.predictedDate > forecastForm.endDate)
  return invalidItem ? t('cash.forecast.invalidItem') : null
}

const buildForecastPayload = (): CashFlowForecastPayload => ({
  forecastDate: forecastForm.forecastDate,
  startDate: forecastForm.startDate,
  endDate: forecastForm.endDate,
  currency: forecastForm.currency || 'CNY',
  openingBalance: forecastForm.openingBalance,
  remark: forecastForm.remark,
  items: forecastForm.items
})

const persistForecast = async (payload: CashFlowForecastPayload) => {
  if (editingSourceId.value === null) await createCashFlowForecastAPI(payload)
  else await createCashFlowForecastVersionAPI(editingSourceId.value, payload)
  ElMessage.success(t('cash.forecast.createSuccess'))
  dialogVisible.value = false
  await getList()
}

const handleCreate = async () => {
  const validationError = getForecastValidationError()
  if (validationError) return ElMessage.warning(validationError)
  saveLoading.value = true
  try {
    await persistForecast(buildForecastPayload())
  } catch (error) {
    console.error('Failed to save forecast:', error)
    ElMessage.error(t('cash.forecast.createFailed'))
  } finally {
    saveLoading.value = false
  }
}

const handleView = async (row: CashFlowForecast) => {
  detailLoading.value = true
  try {
    const response = await getCashFlowForecastAPI(row.id)
    selectedForecast.value = response.data
    detailVisible.value = true
  } catch (error) {
    console.error('Failed to load forecast details:', error)
    ElMessage.error(t('cash.forecast.detailFailed'))
  } finally {
    detailLoading.value = false
  }
}

const getFlowDirectionLabel = (direction: string) => direction === 'INFLOW'
  ? t('cash.forecast.inflow')
  : t('cash.forecast.outflow')

const isLatestVersion = (row: CashFlowForecast) => !list.value.some(candidate =>
  candidate.versionGroupId === row.versionGroupId && candidate.versionNumber > row.versionNumber
)

const handleDelete = async (row: CashFlowForecast) => {
  try {
    await ElMessageBox.confirm(t('cash.forecast.confirmDelete'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await deleteCashFlowForecastAPI(row.id)
    ElMessage.success(t('cash.forecast.deleteSuccess'))
    getList()
  } catch (error) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete forecast:', error)
      ElMessage.error(t('cash.forecast.deleteFailed'))
    }
  }
}

const formatMoney = (value: number | undefined | null) => {
  if (value === undefined || value === null) return '0.00'
  return new Intl.NumberFormat(getLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
}

onMounted(() => {
  getList()
})
</script>

<template>
  <div class="forecast-container">
    <el-card>
      <template #header>
        <div class="card-header">
          <span>{{ t('cash.forecast.title') }}</span>
          <el-button type="primary" @click="handleAdd">
            <el-icon><Plus /></el-icon>
            {{ t('common.add') }}
          </el-button>
        </div>
      </template>
      
      <el-table v-loading="listLoading" :data="list" border style="width: 100%">
        <el-table-column prop="id"  :label="t('cash.forecast.id')" width="80" />
        <el-table-column prop="forecastNo" :label="t('cash.forecast.forecastNo')" width="180" />
        <el-table-column prop="versionNumber" :label="t('cash.forecast.version')" width="90" />
        <el-table-column prop="forecastDate"  :label="t('cash.forecast.forecastDate')" width="150" />
        <el-table-column prop="startDate"  :label="t('cash.forecast.startDate')" width="120" />
        <el-table-column prop="endDate"  :label="t('cash.forecast.endDate')" width="120" />
        <el-table-column prop="openingBalance"  :label="t('cash.forecast.openingBalance')" width="150">
          <template #default="{ row }">
            {{ row.currency }} {{ formatMoney(row.openingBalance) }}
          </template>
        </el-table-column>
        <el-table-column prop="predictedInflow"  :label="t('cash.forecast.predictedInflow')" width="150">
          <template #default="{ row }">
            {{ row.currency }} {{ formatMoney(row.predictedInflow) }}
          </template>
        </el-table-column>
        <el-table-column prop="predictedOutflow"  :label="t('cash.forecast.predictedOutflow')" width="150">
          <template #default="{ row }">
            {{ row.currency }} {{ formatMoney(row.predictedOutflow) }}
          </template>
        </el-table-column>
        <el-table-column prop="predictedClosingBalance"  :label="t('cash.forecast.predictedClosing')" width="150">
          <template #default="{ row }">
            {{ row.currency }} {{ formatMoney(row.predictedClosingBalance) }}
          </template>
        </el-table-column>
        <el-table-column prop="createdAt"  :label="t('cash.forecast.createdAt')" width="180" />
        <el-table-column fixed="right"  :label="t('cash.forecast.operations')" width="150">
          <template #default="{ row }">
            <el-button link type="primary" size="small" :loading="detailLoading" @click="handleView(row as CashFlowForecast)">{{ t('cash.forecast.view') }}</el-button>
            <el-button link type="primary" size="small" v-if="isLatestVersion(row)" @click="handleCreateVersion(row as CashFlowForecast)">{{ t('cash.forecast.newVersion') }}</el-button>
            <el-button link size="small" @click="handleViewVersions(row as CashFlowForecast)">{{ t('cash.forecast.versionHistory') }}</el-button>
            <el-button link type="danger" size="small" v-if="isLatestVersion(row) && row.versionNumber === 1" @click="handleDelete(row as CashFlowForecast)">{{ t('common.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
    <el-dialog v-model="dialogVisible" :title="editingSourceId === null ? t('cash.forecast.createTitle') : t('cash.forecast.newVersion')" width="min(900px, calc(100vw - 32px))">
      <el-form :model="forecastForm" label-width="140px">
        <el-row :gutter="16">
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('cash.forecast.forecastDate')">
              <el-date-picker v-model="forecastForm.forecastDate" type="date" value-format="YYYY-MM-DD" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('cash.forecast.currency')">
              <el-input v-model="forecastForm.currency" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('cash.forecast.startDate')">
              <el-date-picker v-model="forecastForm.startDate" type="date" value-format="YYYY-MM-DD" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('cash.forecast.endDate')">
              <el-date-picker v-model="forecastForm.endDate" type="date" value-format="YYYY-MM-DD" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('cash.forecast.openingBalance')">
              <el-input-number v-model="forecastForm.openingBalance" :min="0" :precision="2" />
            </el-form-item>
          </el-col>
          <el-col :span="24">
            <el-form-item :label="t('cash.forecast.remark')">
              <el-input v-model="forecastForm.remark" type="textarea" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-divider>{{ t('cash.forecast.items') }}</el-divider>
        <el-button type="primary" plain @click="handleAddItem">{{ t('cash.forecast.addItem') }}</el-button>
        <el-table :data="forecastForm.items" border>
          <el-table-column :label="t('cash.forecast.categoryCode')" min-width="130">
            <template #default="{ row }">
              <el-input v-model="row.categoryCode" />
            </template>
          </el-table-column>
          <el-table-column :label="t('cash.forecast.categoryName')" min-width="130">
            <template #default="{ row }">
              <el-input v-model="row.categoryName" />
            </template>
          </el-table-column>
          <el-table-column :label="t('cash.forecast.flowDirection')" width="130">
            <template #default="{ row }">
              <el-select v-model="row.flowDirection">
                <el-option :label="t('cash.forecast.inflow')" value="INFLOW" />
                <el-option :label="t('cash.forecast.outflow')" value="OUTFLOW" />
              </el-select>
            </template>
          </el-table-column>
          <el-table-column :label="t('cash.forecast.amount')" width="140">
            <template #default="{ row }">
              <el-input-number v-model="row.amount" :min="0" :precision="2" />
            </template>
          </el-table-column>
          <el-table-column :label="t('cash.forecast.predictedDate')" width="150">
            <template #default="{ row }">
              <el-date-picker v-model="row.predictedDate" type="date" value-format="YYYY-MM-DD" />
            </template>
          </el-table-column>
          <el-table-column :label="t('cash.forecast.confidenceLevel')" width="130">
            <template #default="{ row }">
              <el-input-number v-model="row.confidenceLevel" :min="0" :max="100" />
            </template>
          </el-table-column>
          <el-table-column :label="t('common.actions')" width="90">
            <template #default="{ $index }">
              <el-button link type="danger" @click="forecastForm.items.splice($index, 1)">{{ t('common.delete') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="saveLoading" @click="handleCreate">{{ t('common.save') }}</el-button>
      </template>
    </el-dialog>
    <el-dialog v-model="versionHistoryVisible" :title="t('cash.forecast.versionHistory')" width="min(700px, calc(100vw - 32px))">
      <el-table :data="versionHistory" border>
        <el-table-column prop="versionNumber" :label="t('cash.forecast.version')" width="100" />
        <el-table-column prop="forecastNo" :label="t('cash.forecast.forecastNo')" />
        <el-table-column prop="createdAt" :label="t('cash.forecast.createdAt')" />
        <el-table-column prop="previousVersionId" :label="t('cash.forecast.previousVersion')" />
      </el-table>
    </el-dialog>
    <el-dialog v-model="detailVisible" :title="t('cash.forecast.detailTitle')" width="min(900px, calc(100vw - 32px))">
      <el-descriptions v-if="selectedForecast" :column="2" border>
        <el-descriptions-item :label="t('cash.forecast.forecastNo')">{{ selectedForecast.forecastNo }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.forecast.forecastDate')">{{ selectedForecast.forecastDate }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.forecast.startDate')">{{ selectedForecast.startDate }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.forecast.endDate')">{{ selectedForecast.endDate }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.forecast.openingBalance')">{{ selectedForecast.currency }} {{ formatMoney(selectedForecast.openingBalance) }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.forecast.predictedInflow')">{{ selectedForecast.currency }} {{ formatMoney(selectedForecast.predictedInflow) }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.forecast.predictedOutflow')">{{ selectedForecast.currency }} {{ formatMoney(selectedForecast.predictedOutflow) }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.forecast.predictedClosing')">{{ selectedForecast.currency }} {{ formatMoney(selectedForecast.predictedClosingBalance) }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.forecast.remark')" :span="2">{{ selectedForecast.remark || '-' }}</el-descriptions-item>
      </el-descriptions>
      <el-divider>{{ t('cash.forecast.items') }}</el-divider>
      <el-table :data="selectedForecast?.items || []" border>
        <el-table-column prop="categoryCode" :label="t('cash.forecast.categoryCode')" />
        <el-table-column prop="categoryName" :label="t('cash.forecast.categoryName')" />
        <el-table-column :label="t('cash.forecast.flowDirection')">
          <template #default="{ row }">{{ getFlowDirectionLabel(row.flowDirection) }}</template>
        </el-table-column>
        <el-table-column prop="amount" :label="t('cash.forecast.amount')">
          <template #default="{ row }">{{ selectedForecast?.currency }} {{ formatMoney(row.amount) }}</template>
        </el-table-column>
        <el-table-column prop="predictedDate" :label="t('cash.forecast.predictedDate')" />
        <el-table-column prop="confidenceLevel" :label="t('cash.forecast.confidenceLevel')">
          <template #default="{ row }">{{ row.confidenceLevel }}%</template>
        </el-table-column>
        <el-table-column prop="description" :label="t('cash.forecast.description')" />
      </el-table>
      <template #footer>
        <el-button @click="detailVisible = false">{{ t('common.close') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.forecast-container {
  padding: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
</style>