<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { Refresh } from '@element-plus/icons-vue'
import type { TagType } from '@/types/ui'
import {
  listAICapabilitiesAPI,
  enableAICapabilityAPI,
  listAIWarehouseRequestsAPI,
  getLocationRecommendationAPI,
  getDemandForecastAPI,
  getRestockSuggestionAPI,
  detectAnomaliesAPI,
  type AICapability,
  type AIWarehouseRequest,
  type LocationRecommendation,
  type DemandForecast,
  type RestockSuggestion,
  type WarehouseAnomaly
} from '@/apis/ai-warehouse'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

type QueryKey = 'capabilities' | 'requests' | 'location' | 'forecast' | 'restock' | 'anomalies'

const activeTab = ref('dashboard')
const warehouseId = ref<number>()
const locationCategory = ref('')
const locationVelocity = ref<number>()
const historicalData = ref('')
const currentStock = ref<number>()
const dailyConsumption = ref<number>()
const sensorData = ref('')
const loading = ref<Record<QueryKey, boolean>>({
  capabilities: false,
  requests: false,
  location: false,
  forecast: false,
  restock: false,
  anomalies: false
})
const capabilities = ref<AICapability[]>([])
const requests = ref<AIWarehouseRequest[]>([])
const locResult = ref<LocationRecommendation | null>(null)
const forecastResult = ref<DemandForecast | null>(null)
const restockResult = ref<RestockSuggestion | null>(null)
const anomalyResult = ref<WarehouseAnomaly | null>(null)
const updatingCapabilityIds = ref<string[]>([])

const requestIds: Record<QueryKey, number> = {
  capabilities: 0,
  requests: 0,
  location: 0,
  forecast: 0,
  restock: 0,
  anomalies: 0
}

let disposed = false

onBeforeUnmount(() => {
  disposed = true
  Object.keys(requestIds).forEach(key => {
    requestIds[key as QueryKey] += 1
  })
})

const isValidWarehouseId = (id: number | undefined): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const getWarehouseId = () => {
  if (!isValidWarehouseId(warehouseId.value)) {
    ElMessage.warning(t('aiWarehouse.validWarehouseId'))
    return null
  }
  return warehouseId.value
}

const runQuery = async <T>(
  key: QueryKey,
  query: () => Promise<T>,
  update: (data: T) => void,
  errorMessage: string
) => {
  const requestId = ++requestIds[key]
  loading.value[key] = true
  try {
    const data = await query()
    if (disposed || requestId !== requestIds[key]) return
    update(data)
  } catch (error: unknown) {
    if (disposed || requestId !== requestIds[key]) return
    console.error(`Failed to load AI warehouse ${key}:`, error)
    ElMessage.error(errorMessage)
  } finally {
    if (!disposed && requestId === requestIds[key]) loading.value[key] = false
  }
}

const loadCapabilities = () => runQuery(
  'capabilities',
  async () => (await listAICapabilitiesAPI()).data ?? [],
  data => { capabilities.value = data },
  t('aiWarehouse.loadCapabilitiesFailed')
)

const loadRequests = () => runQuery(
  'requests',
  async () => (await listAIWarehouseRequestsAPI({ pageNum: 1, pageSize: 50 })).data?.list ?? [],
  data => { requests.value = data },
  t('aiWarehouse.loadRequestsFailed')
)

const loadLocationRecommendations = () => {
  const id = getWarehouseId()
  if (id === null) return
  const category = locationCategory.value.trim()
  const velocity = locationVelocity.value
  if (!category || !Number.isFinite(velocity) || velocity === undefined || velocity < 0) {
    ElMessage.warning(t('aiWarehouse.validLocationInput'))
    return
  }
  return runQuery(
    'location',
    async () => (await getLocationRecommendationAPI(id, { category, velocity })).data?.recommendations ?? null,
    data => { locResult.value = data },
    t('aiWarehouse.loadLocationFailed')
  )
}

const loadForecast = () => {
  const id = getWarehouseId()
  if (id === null) return
  const values = parseNumericSeries(historicalData.value, 3)
  if (!values) {
    ElMessage.warning(t('aiWarehouse.validHistoricalData'))
    return
  }
  return runQuery(
    'forecast',
    async () => (await getDemandForecastAPI(id, { historicalData: values.join(',') })).data?.forecasts ?? null,
    data => { forecastResult.value = data },
    t('aiWarehouse.loadForecastFailed')
  )
}

const loadRestock = () => {
  const id = getWarehouseId()
  if (id === null) return
  const stock = currentStock.value
  const consumption = dailyConsumption.value
  if (!Number.isFinite(stock) || stock === undefined || stock < 0 || !Number.isFinite(consumption) || consumption === undefined || consumption <= 0) {
    ElMessage.warning(t('aiWarehouse.validRestockInput'))
    return
  }
  return runQuery(
    'restock',
    async () => (await getRestockSuggestionAPI(id, { currentStock: stock, dailyConsumption: consumption })).data?.suggestions ?? null,
    data => { restockResult.value = data },
    t('aiWarehouse.loadRestockFailed')
  )
}

const loadAnomalies = () => {
  const id = getWarehouseId()
  if (id === null) return
  const values = parseNumericSeries(sensorData.value, 5, true)
  if (!values) {
    ElMessage.warning(t('aiWarehouse.validSensorData'))
    return
  }
  return runQuery(
    'anomalies',
    async () => (await detectAnomaliesAPI(id, { sensorData: values.join(',') })).data?.anomalies ?? null,
    data => { anomalyResult.value = data },
    t('aiWarehouse.loadAnomaliesFailed')
  )
}

const refreshAll = () => Promise.all([loadCapabilities(), loadRequests()])

const parseNumericSeries = (value: string, minimumLength: number, allowNegative = false) => {
  const parts = value.split(',').map(item => item.trim())
  if (parts.length < minimumLength || parts.some(item => !item)) return null
  const values = parts.map(Number)
  return values.every(item => Number.isFinite(item) && (allowNegative || item >= 0)) ? values : null
}

const toggleCapability = async (capability: AICapability) => {
  const id = capability.capabilityId
  if (!id || updatingCapabilityIds.value.includes(id)) return
  updatingCapabilityIds.value.push(id)
  try {
    await enableAICapabilityAPI(id, !capability.enabled)
    if (disposed) return
    capability.enabled = !capability.enabled
    ElMessage.success(t('aiWarehouse.updateCapabilitySuccess'))
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to update AI capability:', error)
    ElMessage.error(t('aiWarehouse.updateCapabilityFailed'))
  } finally {
    if (!disposed) updatingCapabilityIds.value = updatingCapabilityIds.value.filter(item => item !== id)
  }
}

const getStatusType = (status: AIWarehouseRequest['status']): TagType => {
  const map: Record<AIWarehouseRequest['status'], TagType> = {
    PENDING: 'info',
    PROCESSING: 'warning',
    SUCCESS: 'success',
    FALLBACK_USED: 'warning',
    FAILED: 'danger'
  }
  return map[status]
}

const getStatusLabel = (status: AIWarehouseRequest['status']) =>
  t(`aiWarehouse.status.${status.toLowerCase()}`)

const getUrgencyLabel = (urgency: string) =>
  t(`aiWarehouse.urgency.${urgency.toLowerCase()}`)

const getAnomalyTypeLabel = (type: string) =>
  t(`aiWarehouse.anomalyTypes.${type.toLowerCase()}`)

const formatPercent = (value: number) =>
  Number.isFinite(value) ? `${(value * 100).toFixed(0)}%` : '-'

onMounted(refreshAll)
</script>

<template>
  <div class="aw-container">
    <div class="toolbar">
      <el-input-number
        v-model="warehouseId"
        :min="1"
        :precision="0"
        :placeholder="t('aiWarehouse.warehouseId')"
        controls-position="right"
      />
      <el-button :icon="Refresh" :loading="Object.values(loading).some(Boolean)" @click="refreshAll">
        {{ t('aiWarehouse.refresh') }}
      </el-button>
    </div>

    <el-tabs v-model="activeTab" type="border-card">
      <el-tab-pane :label="t('aiWarehouse.dashboard')" name="dashboard">
        <el-row :gutter="20">
          <el-col :xs="24" :sm="12" :md="6">
            <el-card shadow="hover">
              <div class="stat-value">{{ capabilities.length }}</div>
              <div class="stat-label">{{ t('aiWarehouse.totalCapabilities') }}</div>
            </el-card>
          </el-col>
          <el-col :xs="24" :sm="12" :md="6">
            <el-card shadow="hover">
              <div class="stat-value">{{ capabilities.filter(item => item.enabled).length }}</div>
              <div class="stat-label">{{ t('aiWarehouse.enabledCapabilities') }}</div>
            </el-card>
          </el-col>
          <el-col :xs="24" :sm="12" :md="6">
            <el-card shadow="hover">
              <div class="stat-value">{{ requests.length }}</div>
              <div class="stat-label">{{ t('aiWarehouse.totalRequests') }}</div>
            </el-card>
          </el-col>
          <el-col :xs="24" :sm="12" :md="6">
            <el-card shadow="hover">
              <div class="stat-value">{{ requests.filter(item => item.status === 'SUCCESS').length }}</div>
              <div class="stat-label">{{ t('aiWarehouse.successfulRequests') }}</div>
            </el-card>
          </el-col>
        </el-row>
      </el-tab-pane>

      <el-tab-pane :label="t('aiWarehouse.capabilities')" name="capabilities">
        <el-table :data="capabilities" border stripe v-loading="loading.capabilities">
          <el-table-column prop="capabilityId" :label="t('aiWarehouse.capabilityId')" width="220" />
          <el-table-column prop="capabilityName" :label="t('aiWarehouse.capabilityName')" min-width="160" />
          <el-table-column prop="type" :label="t('aiWarehouse.type')" width="150" />
          <el-table-column prop="endpoint" :label="t('aiWarehouse.endpoint')" min-width="200" show-overflow-tooltip />
          <el-table-column prop="enabled" :label="t('aiWarehouse.statusColumn')" width="100">
            <template #default="{ row }">
              <el-tag :type="row.enabled ? 'success' : 'info'">
                {{ row.enabled ? t('aiWarehouse.enabled') : t('aiWarehouse.disabled') }}
              </el-tag>
            </template>
          </el-table-column>
          <el-table-column :label="t('aiWarehouse.actions')" width="120" fixed="right">
            <template #default="{ row }">
              <el-button
                link
                :type="row.enabled ? 'warning' : 'success'"
                :loading="updatingCapabilityIds.includes(row.capabilityId)"
                @click="toggleCapability(row as AICapability)"
              >
                {{ row.enabled ? t('aiWarehouse.disable') : t('aiWarehouse.enable') }}
              </el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('aiWarehouse.requests')" name="requests">
        <el-table :data="requests" border stripe v-loading="loading.requests">
          <el-table-column prop="id" :label="t('aiWarehouse.id')" width="80" />
          <el-table-column prop="warehouseName" :label="t('aiWarehouse.warehouse')" width="140" />
          <el-table-column prop="capabilityType" :label="t('aiWarehouse.capability')" width="180" />
          <el-table-column prop="requestData" :label="t('aiWarehouse.request')" min-width="200" show-overflow-tooltip />
          <el-table-column prop="responseData" :label="t('aiWarehouse.response')" min-width="200" show-overflow-tooltip />
          <el-table-column prop="status" :label="t('aiWarehouse.statusColumn')" width="140">
            <template #default="{ row }">
              <el-tag :type="getStatusType(row.status)">{{ getStatusLabel(row.status) }}</el-tag>
            </template>
          </el-table-column>
          <el-table-column prop="createdAt" :label="t('aiWarehouse.createdAt')" width="180" />
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('aiWarehouse.locationRecommendations')" name="location">
        <el-form :inline="true" class="section-toolbar">
          <el-form-item :label="t('aiWarehouse.category')">
            <el-input v-model="locationCategory" :placeholder="t('aiWarehouse.enterCategory')" />
          </el-form-item>
          <el-form-item :label="t('aiWarehouse.velocity')">
            <el-input-number v-model="locationVelocity" :min="0" :precision="2" />
          </el-form-item>
          <el-button type="primary" :loading="loading.location" @click="loadLocationRecommendations">
            {{ t('aiWarehouse.query') }}
          </el-button>
        </el-form>
        <div v-loading="loading.location">
          <el-descriptions v-if="locResult" :column="2" border>
            <el-descriptions-item :label="t('aiWarehouse.recommendedZone')">{{ locResult.recommendedZone }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.category')">{{ locResult.category }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.velocity')">{{ locResult.velocity }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.method')">{{ locResult.method }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.adjacentCategories')">{{ locResult.adjacentCategories.join(', ') }}</el-descriptions-item>
          </el-descriptions>
          <el-empty v-else :description="t('aiWarehouse.noResult')" />
        </div>
      </el-tab-pane>

      <el-tab-pane :label="t('aiWarehouse.demandForecast')" name="forecast">
        <el-form :inline="true" class="section-toolbar">
          <el-form-item :label="t('aiWarehouse.historicalData')">
            <el-input v-model="historicalData" :placeholder="t('aiWarehouse.historicalDataPlaceholder')" />
          </el-form-item>
          <el-button type="primary" :loading="loading.forecast" @click="loadForecast">
            {{ t('aiWarehouse.query') }}
          </el-button>
        </el-form>
        <div v-loading="loading.forecast">
          <el-descriptions v-if="forecastResult" :column="2" border>
            <el-descriptions-item :label="t('aiWarehouse.forecast')">{{ forecastResult.forecast }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.safetyStock')">{{ forecastResult.safetyStock }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.confidence')">{{ formatPercent(forecastResult.confidence) }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.method')">{{ forecastResult.method }}</el-descriptions-item>
          </el-descriptions>
          <el-empty v-else :description="t('aiWarehouse.noResult')" />
        </div>
      </el-tab-pane>

      <el-tab-pane :label="t('aiWarehouse.restockSuggestions')" name="restock">
        <el-form :inline="true" class="section-toolbar">
          <el-form-item :label="t('aiWarehouse.currentStock')">
            <el-input-number v-model="currentStock" :min="0" :precision="2" />
          </el-form-item>
          <el-form-item :label="t('aiWarehouse.dailyConsumption')">
            <el-input-number v-model="dailyConsumption" :min="0.01" :precision="2" />
          </el-form-item>
          <el-button type="primary" :loading="loading.restock" @click="loadRestock">
            {{ t('aiWarehouse.query') }}
          </el-button>
        </el-form>
        <div v-loading="loading.restock">
          <el-descriptions v-if="restockResult" :column="2" border>
            <el-descriptions-item :label="t('aiWarehouse.currentStock')">{{ restockResult.currentStock }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.dailyConsumption')">{{ restockResult.dailyConsumption }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.reorderPoint')">{{ restockResult.reorderPoint }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.suggestedQuantity')">{{ restockResult.suggestedQuantity }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.urgencyColumn')">{{ getUrgencyLabel(restockResult.urgency) }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.leadTimeDays')">{{ restockResult.leadTimeDays }}</el-descriptions-item>
          </el-descriptions>
          <el-empty v-else :description="t('aiWarehouse.noResult')" />
        </div>
      </el-tab-pane>

      <el-tab-pane :label="t('aiWarehouse.anomalyDetection')" name="anomalies">
        <el-form :inline="true" class="section-toolbar">
          <el-form-item :label="t('aiWarehouse.sensorData')">
            <el-input v-model="sensorData" :placeholder="t('aiWarehouse.sensorDataPlaceholder')" />
          </el-form-item>
          <el-button type="primary" :loading="loading.anomalies" @click="loadAnomalies">
            {{ t('aiWarehouse.query') }}
          </el-button>
        </el-form>
        <div v-loading="loading.anomalies">
          <el-descriptions v-if="anomalyResult" :column="2" border>
            <el-descriptions-item :label="t('aiWarehouse.isAnomaly')">{{ anomalyResult.isAnomaly ? t('aiWarehouse.enabled') : t('aiWarehouse.disabled') }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.anomalyType')">{{ getAnomalyTypeLabel(anomalyResult.anomalyType) }}</el-descriptions-item>
            <el-descriptions-item v-if="anomalyResult.lowerBound !== undefined" :label="t('aiWarehouse.lowerBound')">{{ anomalyResult.lowerBound }}</el-descriptions-item>
            <el-descriptions-item v-if="anomalyResult.upperBound !== undefined" :label="t('aiWarehouse.upperBound')">{{ anomalyResult.upperBound }}</el-descriptions-item>
            <el-descriptions-item v-if="anomalyResult.confidence !== undefined" :label="t('aiWarehouse.confidence')">{{ formatPercent(anomalyResult.confidence) }}</el-descriptions-item>
            <el-descriptions-item :label="t('aiWarehouse.method')">{{ anomalyResult.method }}</el-descriptions-item>
          </el-descriptions>
          <el-empty v-else :description="t('aiWarehouse.noResult')" />
        </div>
      </el-tab-pane>
    </el-tabs>
  </div>
</template>

<style scoped>
.aw-container {
  padding: 20px;
}

.toolbar {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-bottom: 16px;
}

.stat-value {
  font-size: 28px;
  font-weight: bold;
  color: #303133;
  text-align: center;
}

.stat-label {
  font-size: 14px;
  color: #909399;
  text-align: center;
  margin-top: 5px;
}

.section-toolbar {
  margin-bottom: 12px;
}
</style>
