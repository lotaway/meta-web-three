<script setup lang="ts">
import { computed, ref, onMounted } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage } from 'element-plus'
import { Search, Plus, Refresh, Check, Edit, Document } from '@element-plus/icons-vue'
import {
  getForecastByWarehouseAPI,
  getAllModelsAPI,
  createForecastAPI,
  confirmForecastAPI,
  adjustForecastAPI,
  recordActualSalesAPI,
  createModelAPI,
  trainModelAPI,
  deployModelAPI,
  type Forecast,
  type ForecastModel,
  type ForecastQueryParam
} from '@/apis/forecasting'
import { formatDateTime } from '@/utils/datetime'
import {
  getForecastWarehouseId,
  filterForecasts,
  isForecastFormValid,
  buildForecastPayload,
  getInitialForecastForm,
  isModelFormValid,
  buildModelPayload,
  getInitialModelForm
} from './forecasting.utils'

const { t } = useI18n()

const listQuery = ref<ForecastQueryParam>({ warehouseId: 1, skuCode: '', status: '' })
const list = ref<Forecast[]>([])
const listLoading = ref(true)
const total = ref(0)

const modelList = ref<ForecastModel[]>([])
const modelLoading = ref(false)

const activeTab = ref('forecast')
const dialogVisible = ref(false)
const dialogLoading = ref(false)
const modelDialogVisible = ref(false)
const modelFormLoading = ref(false)

const formData = ref({
  skuCode: '',
  skuName: '',
  warehouseId: 1,
  forecastDate: '',
  quantity: 100,
  modelName: ''
})

const modelFormData = ref({
  modelName: '',
  modelType: 'DEMAND_FORECAST',
  algorithm: 'ARIMA',
  trainingDays: 30
})

const statusOptions = computed(() => [
  { label: t('aiForecasting.statusPending'), value: 'PENDING' },
  { label: t('aiForecasting.statusConfirmed'), value: 'CONFIRMED' },
  { label: t('aiForecasting.statusAdjusted'), value: 'ADJUSTED' },
  { label: t('aiForecasting.statusActualRecorded'), value: 'ACTUAL_RECORDED' }
])

const modelStatusOptions = computed(() => [
  { label: t('aiForecasting.modelStatusDraft'), value: 'DRAFT' },
  { label: t('aiForecasting.modelStatusTraining'), value: 'TRAINING' },
  { label: t('aiForecasting.modelStatusTrained'), value: 'TRAINED' },
  { label: t('aiForecasting.modelStatusDeployed'), value: 'DEPLOYED' },
  { label: t('aiForecasting.modelStatusArchived'), value: 'ARCHIVED' }
])

const algorithmOptions = [
  { label: 'ARIMA', value: 'ARIMA' },
  { label: 'Prophet', value: 'PROPHET' },
  { label: 'LSTM', value: 'LSTM' },
  { label: 'XGBoost', value: 'XGBOOST' }
]

const adjustDialogVisible = ref(false)
const adjustForm = ref({ id: 0, newQuantity: 0 })

const getList = async () => {
  listLoading.value = true
  try {
    const warehouseId = getForecastWarehouseId(listQuery.value.warehouseId)
    if (warehouseId === null) return clearForecastList()
    const response = await getForecastByWarehouseAPI(warehouseId)
    list.value = filterForecasts(response.data || [], listQuery.value)
    total.value = list.value.length
  } catch (error: unknown) {
    reportForecastLoadFailure(error)
  } finally {
    listLoading.value = false
  }
}

const clearForecastList = () => {
  ElMessage.warning(t('aiForecasting.warehouseIdRequired'))
  list.value = []
  total.value = 0
}

const reportForecastLoadFailure = (error: unknown) => {
  console.error('Failed to load forecasts', error)
  ElMessage.error(t('message.operationFailed'))
}

const getModels = async () => {
  modelLoading.value = true
  try {
    const response = await getAllModelsAPI()
    modelList.value = response.data || []
  } catch (error: unknown) {
    console.error('Failed to load forecast models', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    modelLoading.value = false
  }
}

onMounted(() => {
  getList()
  getModels()
})

const handleSearch = () => getList()

const handleReset = () => {
  listQuery.value = { warehouseId: 1, skuCode: '', status: '' }
  getList()
}

const validateForecastForm = () => {
  if (isForecastFormValid(formData.value)) return true
  ElMessage.warning(t('aiForecasting.requiredFields'))
  return false
}

const reportForecastCreateFailure = (error: unknown) => {
  console.error('Failed to create forecast', error)
  ElMessage.error(t('message.operationFailed'))
}

const handleCreate = async () => {
  if (dialogLoading.value || !validateForecastForm()) return
  dialogLoading.value = true
  try {
    await createForecastAPI(buildForecastPayload(formData.value))
    ElMessage.success(t('message.operationSuccess'))
    dialogVisible.value = false
    formData.value = getInitialForecastForm()
    await getList()
  } catch (error: unknown) {
    reportForecastCreateFailure(error)
  } finally {
    dialogLoading.value = false
  }
}

const handleConfirm = async (row: Forecast) => {
  try {
    await confirmForecastAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    getList()
  } catch (error: unknown) {
    console.error('Failed to confirm forecast', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const handleAdjust = (row: Forecast) => {
  adjustForm.value = { id: row.id, newQuantity: row.predictedQuantity }
  adjustDialogVisible.value = true
}

const submitAdjust = async () => {
  try {
    await adjustForecastAPI(adjustForm.value.id, adjustForm.value.newQuantity)
    ElMessage.success(t('message.operationSuccess'))
    adjustDialogVisible.value = false
    getList()
  } catch (error: unknown) {
    console.error('Failed to adjust forecast', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const handleRecordActual = async (row: Forecast) => {
  try {
    await recordActualSalesAPI(row.id, row.actualQuantity || 0)
    ElMessage.success(t('message.operationSuccess'))
    getList()
  } catch (error: unknown) {
    console.error('Failed to record actual sales', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const validateModelForm = () => {
  if (isModelFormValid(modelFormData.value)) return true
  ElMessage.warning(t('aiForecasting.modelNameRequired'))
  return false
}

const reportModelCreateFailure = (error: unknown) => {
  console.error('Failed to create forecast model', error)
  ElMessage.error(t('message.operationFailed'))
}

const handleCreateModel = async () => {
  if (modelFormLoading.value || !validateModelForm()) return
  modelFormLoading.value = true
  try {
    await createModelAPI(buildModelPayload(modelFormData.value))
    ElMessage.success(t('message.operationSuccess'))
    modelDialogVisible.value = false
    modelFormData.value = getInitialModelForm()
    await getModels()
  } catch (error: unknown) {
    reportModelCreateFailure(error)
  } finally {
    modelFormLoading.value = false
  }
}

const handleTrainModel = async (row: ForecastModel) => {
  try {
    await trainModelAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    getModels()
  } catch (error: unknown) {
    console.error('Failed to train forecast model', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const handleDeployModel = async (row: ForecastModel) => {
  try {
    await deployModelAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    getModels()
  } catch (error: unknown) {
    console.error('Failed to deploy forecast model', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const getStatusLabel = (status: string) => {
  const option = statusOptions.value.find(s => s.value === status)
  return option?.label || status
}

const getModelStatusLabel = (status: string) => {
  const option = modelStatusOptions.value.find(s => s.value === status)
  return option?.label || status
}

const getModelTypeLabel = (modelType: string) => {
  if (modelType === 'DEMAND_FORECAST') return t('aiForecasting.demandForecast')
  if (modelType === 'SALES_FORECAST') return t('aiForecasting.salesForecast')
  return modelType
}

type StatusTagType = 'info' | 'warning' | 'primary' | 'success' | 'danger'

const getStatusType = (status: string): StatusTagType => {
  const statusMap: Record<string, StatusTagType> = {
    PENDING: 'warning',
    CONFIRMED: 'success',
    ADJUSTED: 'primary',
    ACTUAL_RECORDED: 'info',
    DRAFT: 'info',
    TRAINING: 'warning',
    TRAINED: 'primary',
    DEPLOYED: 'success',
    ARCHIVED: 'info'
  }
  return statusMap[status] || 'info'
}

</script>

<template>
  <div class="forecasting-container">
    <el-tabs v-model="activeTab" type="border-card">
      <el-tab-pane :label="t('aiForecasting.forecastManagement')" name="forecast">
        <el-card class="search-card">
          <el-form :inline="true" :model="listQuery" class="search-form">
            <el-form-item :label="t('aiForecasting.warehouseId')">
              <el-input-number v-model="listQuery.warehouseId" :min="1" />
            </el-form-item>
            <el-form-item :label="t('aiForecasting.skuCode')">
              <el-input v-model="listQuery.skuCode" :placeholder="t('aiForecasting.enterSkuCode')" clearable />
            </el-form-item>
            <el-form-item :label="t('aiForecasting.status')">
              <el-select v-model="listQuery.status" :placeholder="t('aiForecasting.selectStatus')" clearable>
                <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
            <el-form-item>
              <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
              <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
              <el-button type="success" :icon="Plus" @click="dialogVisible = true">{{ t('aiForecasting.createForecast') }}</el-button>
            </el-form-item>
          </el-form>
        </el-card>

        <el-card class="table-card">
          <el-table v-loading="listLoading" :data="list" border stripe>
            <el-table-column :label="t('common.id')" prop="id" width="80" />
            <el-table-column :label="t('aiForecasting.skuCode')" prop="skuCode" min-width="120" />
            <el-table-column :label="t('aiForecasting.skuName')" prop="skuName" min-width="150" />
            <el-table-column :label="t('aiForecasting.forecastDate')" min-width="120">
              <template #default="{ row }">
                {{ row.forecastDate ? row.forecastDate.split('T')[0] : '-' }}
              </template>
            </el-table-column>
            <el-table-column :label="t('aiForecasting.predictedQuantity')" prop="predictedQuantity" min-width="120" />
            <el-table-column :label="t('aiForecasting.actualQuantity')" prop="actualQuantity" min-width="100">
              <template #default="{ row }">
                {{ row.actualQuantity || '-' }}
              </template>
            </el-table-column>
            <el-table-column :label="t('aiForecasting.accuracy')" prop="accuracy" min-width="100">
              <template #default="{ row }">
                {{ row.accuracy ? `${row.accuracy.toFixed(1)}%` : '-' }}
              </template>
            </el-table-column>
            <el-table-column :label="t('aiForecasting.status')" min-width="120">
              <template #default="{ row }">
                <el-tag :type="getStatusType(row.status)">
                  {{ getStatusLabel(row.status) }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column :label="t('common.createdAt')" min-width="160">
              <template #default="{ row }">
                {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
              </template>
            </el-table-column>
            <el-table-column :label="t('common.actions')" width="200" fixed="right">
              <template #default="{ row }">
                <el-button v-if="row.status === 'PENDING'" type="success" size="small" :icon="Check" @click="handleConfirm(row as Forecast)">{{ t('common.confirm') }}</el-button>
                <el-button v-if="row.status === 'CONFIRMED' || row.status === 'PENDING'" type="primary" size="small" :icon="Edit" @click="handleAdjust(row as Forecast)">{{ t('aiForecasting.adjust') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
        </el-card>
      </el-tab-pane>

      <el-tab-pane :label="t('aiForecasting.modelManagement')" name="model">
        <el-card class="search-card">
          <el-form :inline="true">
            <el-form-item>
              <el-button type="success" :icon="Plus" @click="modelDialogVisible = true">{{ t('aiForecasting.createModel') }}</el-button>
              <el-button :icon="Refresh" @click="getModels">{{ t('common.refresh') }}</el-button>
            </el-form-item>
          </el-form>
        </el-card>

        <el-card class="table-card">
          <el-table v-loading="modelLoading" :data="modelList" border stripe>
            <el-table-column :label="t('common.id')" prop="id" width="80" />
            <el-table-column :label="t('aiForecasting.modelName')" prop="modelName" min-width="150" />
            <el-table-column :label="t('aiForecasting.modelType')" prop="modelType" min-width="120">
              <template #default="{ row }">
                {{ getModelTypeLabel(row.modelType) }}
              </template>
            </el-table-column>
            <el-table-column :label="t('aiForecasting.algorithm')" prop="algorithm" min-width="100" />
            <el-table-column :label="t('aiForecasting.trainingDays')" prop="trainingDays" min-width="120" />
            <el-table-column :label="t('aiForecasting.status')" min-width="120">
              <template #default="{ row }">
                <el-tag :type="getStatusType(row.status)">
                  {{ getModelStatusLabel(row.status) }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column :label="t('common.createdAt')" min-width="160">
              <template #default="{ row }">
                {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
              </template>
            </el-table-column>
            <el-table-column :label="t('common.actions')" width="200" fixed="right">
              <template #default="{ row }">
                <el-button v-if="row.status === 'TRAINED'" type="success" size="small" @click="handleDeployModel(row as ForecastModel)">{{ t('aiForecasting.deploy') }}</el-button>
                <el-button v-if="row.status === 'DRAFT' || row.status === 'ARCHIVED'" type="primary" size="small" @click="handleTrainModel(row as ForecastModel)">{{ t('aiForecasting.train') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
        </el-card>
      </el-tab-pane>
    </el-tabs>

    <el-dialog v-model="dialogVisible" :title="t('aiForecasting.createForecast')" width="min(500px, calc(100vw - 32px))">
      <el-form :model="formData" label-width="120px">
        <el-form-item :label="t('aiForecasting.warehouseId')" required>
          <el-input-number v-model="formData.warehouseId" :min="1" style="width: 100%" />
        </el-form-item>
        <el-form-item :label="t('aiForecasting.skuCode')" required>
          <el-input v-model="formData.skuCode" :placeholder="t('aiForecasting.enterSkuCode')" />
        </el-form-item>
        <el-form-item :label="t('aiForecasting.skuName')">
          <el-input v-model="formData.skuName" :placeholder="t('aiForecasting.enterSkuName')" />
        </el-form-item>
        <el-form-item :label="t('aiForecasting.forecastDate')" required>
          <el-date-picker v-model="formData.forecastDate" type="date" value-format="YYYY-MM-DD" :placeholder="t('aiForecasting.selectDate')" style="width: 100%" />
        </el-form-item>
        <el-form-item :label="t('aiForecasting.quantity')">
          <el-input-number v-model="formData.quantity" :min="1" style="width: 100%" />
        </el-form-item>
        <el-form-item :label="t('aiForecasting.modelName')">
          <el-input v-model="formData.modelName" :placeholder="t('aiForecasting.optionalModelName')" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="dialogLoading" @click="handleCreate">{{ t('common.create') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="modelDialogVisible" :title="t('aiForecasting.createForecastModel')" width="min(500px, calc(100vw - 32px))">
      <el-form :model="modelFormData" label-width="120px">
        <el-form-item :label="t('aiForecasting.modelName')" required>
          <el-input v-model="modelFormData.modelName" :placeholder="t('aiForecasting.enterModelName')" />
        </el-form-item>
        <el-form-item :label="t('aiForecasting.modelType')">
          <el-select v-model="modelFormData.modelType" style="width: 100%">
            <el-option :label="t('aiForecasting.demandForecast')" value="DEMAND_FORECAST" />
            <el-option :label="t('aiForecasting.salesForecast')" value="SALES_FORECAST" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('aiForecasting.algorithm')">
          <el-select v-model="modelFormData.algorithm" style="width: 100%">
            <el-option v-for="item in algorithmOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('aiForecasting.trainingDays')">
          <el-input-number v-model="modelFormData.trainingDays" :min="1" :max="365" style="width: 100%" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="modelDialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="modelFormLoading" @click="handleCreateModel">{{ t('common.create') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="adjustDialogVisible" :title="t('aiForecasting.adjustForecast')" width="min(400px, calc(100vw - 32px))">
      <el-form label-width="120px">
        <el-form-item :label="t('aiForecasting.newQuantity')">
          <el-input-number v-model="adjustForm.newQuantity" :min="0" style="width: 100%" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="adjustDialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" @click="submitAdjust">{{ t('common.submit') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.forecasting-container {
  padding: 20px;
}

.search-card {
  margin-bottom: 20px;
}

.search-form {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.table-card {
  min-height: 400px;
}
</style>