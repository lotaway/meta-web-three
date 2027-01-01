<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, reactive, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Refresh, Warning } from '@element-plus/icons-vue'
import {
  getRiskEventListAPI,
  getRiskStatisticsAPI,
  updateRiskEventStatusAPI,
  type RiskEvent,
  type RiskEventQueryParams
} from '@/apis/riskControl'
import { DEFAULT_PAGE_SIZE, PAGE_SIZE_OPTIONS } from '@/constants'
import { t } from '@/locales'

const loading = ref(false)
const statistics = ref<{
  total: number
  high: number
  medium: number
  low: number
  reviewPending: number
}>({
  total: 0,
  high: 0,
  medium: 0,
  low: 0,
  reviewPending: 0
})

const eventQuery = reactive<RiskEventQueryParams>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  userId: '',
  scene: '',
  riskLevel: '',
  decision: '',
  status: undefined
})

const eventList = ref<RiskEvent[]>([])
const eventTotal = ref(0)

const eventDialogVisible = ref(false)
const eventDetail = ref<RiskEvent | null>(null)
let statisticsRequestId = 0
let eventRequestId = 0
let disposed = false

const riskLevelOptions = computed(() => [
  { label: t('riskControl.levelHigh'), value: 'HIGH' },
  { label: t('riskControl.levelMedium'), value: 'MEDIUM' },
  { label: t('riskControl.levelLow'), value: 'LOW' }
])

const decisionOptions = computed(() => [
  { label: t('riskControl.decisionPass'), value: 'PASS' },
  { label: t('riskControl.decisionReview'), value: 'REVIEW' },
  { label: t('riskControl.decisionReject'), value: 'REJECT' }
])

const sceneOptions = computed(() => [
  { label: t('riskControl.sceneOrder'), value: 'ORDER' },
  { label: t('riskControl.scenePayment'), value: 'PAYMENT' },
  { label: t('riskControl.sceneLogin'), value: 'LOGIN' },
  { label: t('riskControl.sceneRegister'), value: 'REGISTER' }
])

const getStatistics = async () => {
  if (disposed) return
  const requestId = ++statisticsRequestId
  try {
    const res = await getRiskStatisticsAPI()
    if (!disposed && requestId === statisticsRequestId) statistics.value = res.data
  } catch (error: unknown) {
    if (!disposed && requestId === statisticsRequestId) {
      console.error('Failed to load risk statistics:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

const getEventList = async () => {
  if (disposed) return
  const requestId = ++eventRequestId
  const query = { ...eventQuery }
  loading.value = true
  try {
    const res = await getRiskEventListAPI(query)
    if (disposed || requestId !== eventRequestId) return
    eventList.value = res.data.list
    eventTotal.value = res.data.total
  } catch (error: unknown) {
    if (disposed || requestId !== eventRequestId) return
    console.error('Failed to load risk events:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    if (!disposed && requestId === eventRequestId) loading.value = false
  }
}

const handleEventSearch = () => {
  eventQuery.pageNum = 1
  getEventList()
}

const handleEventReset = () => {
  Object.assign(eventQuery, {
    pageNum: 1,
    pageSize: DEFAULT_PAGE_SIZE,
    userId: '',
    scene: '',
    riskLevel: '',
    decision: '',
    status: undefined
  })
  getEventList()
}

const handleEventView = (row: RiskEvent) => {
  eventDetail.value = { ...row }
  eventDialogVisible.value = true
}

const confirmRiskEventAction = async (confirmMessage: string) => {
  try {
    await ElMessageBox.confirm(confirmMessage, t('common.warning'), { type: 'info' })
    return true
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return false
    console.error('Failed to confirm risk event action:', error)
    ElMessage.error(t('message.operationFailed'))
    return false
  }
}

async function updateRiskEventStatus(row: RiskEvent, status: 1 | 2, confirmMessage: string) {
  const eventId = row.id
  if (typeof eventId !== 'number' || !Number.isSafeInteger(eventId) || eventId <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  if (!(await confirmRiskEventAction(confirmMessage))) return
  try {
    await updateRiskEventStatusAPI(eventId, status)
    await Promise.all([getEventList(), getStatistics()])
    ElMessage.success(t('message.operationSuccess'))
  } catch (error: unknown) {
    console.error('Failed to update risk event status:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const handleEventProcess = (row: RiskEvent) => updateRiskEventStatus(row, 1, t('riskControl.confirmProcess'))

const handleEventIgnore = (row: RiskEvent) => updateRiskEventStatus(row, 2, t('riskControl.confirmIgnore'))

const getRiskLevelTagType = (level?: string): 'success' | 'warning' | 'danger' | 'info' | 'primary' => {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = {
    HIGH: 'danger',
    MEDIUM: 'warning',
    LOW: 'success'
  }
  return map[level ?? ''] || 'info'
}

const getRiskLevelText = (level?: string) => {
  const labels: Record<string, string> = {
    HIGH: t('riskControl.levelHigh'),
    MEDIUM: t('riskControl.levelMedium'),
    LOW: t('riskControl.levelLow')
  }
  return labels[level ?? ''] ?? t('common.unknown')
}

const getDecisionText = (decision?: string) => {
  const labels: Record<string, string> = {
    PASS: t('riskControl.decisionPass'),
    REVIEW: t('riskControl.decisionReview'),
    REJECT: t('riskControl.decisionReject')
  }
  return labels[decision ?? ''] ?? t('common.unknown')
}

const getStatusText = (status?: number) => {
  if (status === 1) return t('riskControl.processed')
  if (status === 2) return t('riskControl.ignored')
  return t('riskControl.pending')
}

const getDecisionTagType = (decision?: string): 'success' | 'warning' | 'danger' | 'info' | 'primary' => {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = {
    PASS: 'success',
    REVIEW: 'warning',
    REJECT: 'danger'
  }
  return map[decision ?? ''] || 'info'
}

const formatTime = (timestamp?: number) => {
  if (!timestamp) return '-'
  return new Date(timestamp).toLocaleString()
}

onMounted(() => {
  getStatistics()
  getEventList()
})

onBeforeUnmount(() => {
  disposed = true
  statisticsRequestId += 1
  eventRequestId += 1
})
</script>

<template>
  <div class="risk-control-container">
    <div>

        <el-row :gutter="20" class="statistics-row">
          <el-col :xs="24" :sm="12" :md="6">
            <el-card class="stat-card">
              <div class="stat-content">
                <div class="stat-value">{{ statistics.total }}</div>
                <div class="stat-label">{{ t('riskControl.totalEvents') }}</div>
              </div>
            </el-card>
          </el-col>
          <el-col :xs="24" :sm="12" :md="6">
            <el-card class="stat-card high">
              <div class="stat-content">
                <el-icon><Warning /></el-icon>
                <div class="stat-value">{{ statistics.high }}</div>
                <div class="stat-label">{{ t('riskControl.highRisk') }}</div>
              </div>
            </el-card>
          </el-col>
          <el-col :xs="24" :sm="12" :md="6">
            <el-card class="stat-card medium">
              <div class="stat-content">
                <div class="stat-value">{{ statistics.medium }}</div>
                <div class="stat-label">{{ t('riskControl.mediumRisk') }}</div>
              </div>
            </el-card>
          </el-col>
          <el-col :xs="24" :sm="12" :md="6">
            <el-card class="stat-card review">
              <div class="stat-content">
                <div class="stat-value">{{ statistics.reviewPending }}</div>
                <div class="stat-label">{{ t('riskControl.pendingReview') }}</div>
              </div>
            </el-card>
          </el-col>
        </el-row>

        <el-card class="search-card">
          <el-form :inline="true" :model="eventQuery">
            <el-form-item  :label="t('riskControl.userId')">
              <el-input v-model="eventQuery.userId"  :placeholder="t('riskControl.userId')" clearable />
            </el-form-item>
            <el-form-item  :label="t('riskControl.scene')">
              <el-select v-model="eventQuery.scene"  :placeholder="t('riskControl.selectScene')" clearable>
                <el-option v-for="item in sceneOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
            <el-form-item  :label="t('riskControl.riskLevel')">
              <el-select v-model="eventQuery.riskLevel"  :placeholder="t('riskControl.selectLevel')" clearable>
                <el-option v-for="item in riskLevelOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
            <el-form-item  :label="t('riskControl.decision')">
              <el-select v-model="eventQuery.decision"  :placeholder="t('riskControl.selectDecision')" clearable>
                <el-option v-for="item in decisionOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
            <el-form-item>
              <el-button type="primary" :icon="Search" @click="handleEventSearch">{{ t('common.search') }}</el-button>
              <el-button :icon="Refresh" @click="handleEventReset">{{ t('common.reset') }}</el-button>
            </el-form-item>
          </el-form>
        </el-card>

        <el-card class="table-card">
          <el-table :data="eventList" v-loading="loading" stripe>
            <el-table-column prop="eventId"  :label="t('riskControl.eventId')" width="180" />
            <el-table-column prop="userId"  :label="t('riskControl.userId')" width="120" />
            <el-table-column prop="scene"  :label="t('riskControl.scene')" width="100" />
            <el-table-column prop="eventType"  :label="t('riskControl.eventType')" width="120" />
            <el-table-column prop="riskScore"  :label="t('riskControl.score')" width="80" />
            <el-table-column prop="riskLevel"  :label="t('riskControl.riskLevel')" width="100">
              <template #default="{ row }">
                <el-tag :type="getRiskLevelTagType(row.riskLevel)">
                  {{ getRiskLevelText(row.riskLevel) }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="decision"  :label="t('riskControl.decision')" width="100">
              <template #default="{ row }">
                <el-tag :type="getDecisionTagType(row.decision)">
                  {{ getDecisionText(row.decision) }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="status"  :label="t('riskControl.status')" width="100">
              <template #default="{ row }">
                <el-tag :type="row.status === 1 ? 'success' : row.status === 2 ? 'info' : 'warning'">
                  {{ getStatusText(row.status) }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="createTime"  :label="t('riskControl.createTime')" width="160">
              <template #default="{ row }">
                {{ formatTime(row.createTime) }}
              </template>
            </el-table-column>
            <el-table-column  :label="t('riskControl.actions')" width="180" fixed="right">
              <template #default="{ row }">
                <el-button link type="primary" size="small" @click="handleEventView(row)">{{ t('common.view') }}</el-button>
                <el-button v-if="row.status === 0" link type="success" size="small" @click="handleEventProcess(row)">{{ t('riskControl.process') }}</el-button>
                <el-button v-if="row.status === 0" link type="info" size="small" @click="handleEventIgnore(row)">{{ t('riskControl.ignore') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
          <el-pagination
            v-model:current-page="eventQuery.pageNum"
            v-model:page-size="eventQuery.pageSize"
            :page-sizes="PAGE_SIZE_OPTIONS"
            :total="eventTotal"
            layout="total, sizes, prev, pager, next, jumper"
            @size-change="getEventList"
            @current-change="getEventList"
            class="pagination"
          />
        </el-card>
    </div>

    <el-dialog v-model="eventDialogVisible"  :title="t('riskControl.eventDetails')" width="min(600px, calc(100vw - 32px))">
      <el-descriptions v-if="eventDetail" :column="2" border>
        <el-descriptions-item  :label="t('riskControl.eventId')">{{ eventDetail?.eventId }}</el-descriptions-item>
        <el-descriptions-item  :label="t('riskControl.userId')">{{ eventDetail?.userId }}</el-descriptions-item>
        <el-descriptions-item  :label="t('riskControl.scene')">{{ eventDetail?.scene }}</el-descriptions-item>
        <el-descriptions-item  :label="t('riskControl.eventType')">{{ eventDetail?.eventType }}</el-descriptions-item>
        <el-descriptions-item  :label="t('riskControl.score')">{{ eventDetail?.riskScore }}</el-descriptions-item>
        <el-descriptions-item  :label="t('riskControl.riskLevel')">
          <el-tag :type="getRiskLevelTagType(eventDetail?.riskLevel ?? '')">
            {{ getRiskLevelText(eventDetail?.riskLevel) }}
          </el-tag>
        </el-descriptions-item>
        <el-descriptions-item  :label="t('riskControl.decision')">
          <el-tag :type="getDecisionTagType(eventDetail?.decision ?? '')">
            {{ getDecisionText(eventDetail?.decision) }}
          </el-tag>
        </el-descriptions-item>
        <el-descriptions-item  :label="t('riskControl.description')" :span="2">{{ eventDetail?.description }}</el-descriptions-item>
        <el-descriptions-item  :label="t('riskControl.details')" :span="2">{{ eventDetail?.details }}</el-descriptions-item>
        <el-descriptions-item  :label="t('riskControl.createTime')">{{ formatTime(eventDetail?.createTime ?? 0) }}</el-descriptions-item>
        <el-descriptions-item  :label="t('riskControl.updateTime')">{{ formatTime(eventDetail?.updateTime ?? 0) }}</el-descriptions-item>
      </el-descriptions>
    </el-dialog>
  </div>
</template>

<style scoped>
.risk-control-container {
  padding: 20px;
}

.statistics-row {
  margin-bottom: 20px;
}

.stat-card {
  text-align: center;
}

.stat-card.high {
  border-top: 3px solid #f56c6c;
}

.stat-card.medium {
  border-top: 3px solid #e6a23c;
}

.stat-card.review {
  border-top: 3px solid #409eff;
}

.stat-content {
  padding: 10px;
}

.stat-content .el-icon {
  font-size: 24px;
  color: #f56c6c;
  margin-bottom: 8px;
}

.stat-value {
  font-size: 28px;
  font-weight: bold;
  color: #303133;
}

.stat-label {
  font-size: 14px;
  color: #909399;
  margin-top: 5px;
}

.search-card {
  margin-bottom: 20px;
}

.table-card {
  margin-bottom: 20px;
}

.pagination {
  margin-top: 20px;
  justify-content: flex-end;
}
</style>
