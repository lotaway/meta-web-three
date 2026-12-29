<template>
  <div class="app-container">
    <el-card class="detail-card">
      <template #header>
        <div class="card-header">
          <span>{{ t('mes.workOrder.detail') }}</span>
          <el-button type="primary" @click="handleBack">
            {{ t('mes.workOrder.back') }}
          </el-button>
        </div>
      </template>

      <div v-loading="loading" class="detail-content">
        <el-descriptions :column="2" border>
          <el-descriptions-item :label="t('common.id')">
            {{ workOrder?.id }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.workOrderNo')">
            {{ workOrder?.workOrderNo }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.productCode')">
            {{ workOrder?.productCode }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.productName')">
            {{ workOrder?.productName }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.quantity')">
            {{ workOrder?.quantity }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.completedQuantity')">
            {{ workOrder?.completedQuantity || 0 }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.status')">
            <el-tag :type="getStatusType(workOrder?.status || '')">
              {{ workOrder?.status ? t(`mes.workOrder.status${workOrder.status}`) : '-' }}
            </el-tag>
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.typeCode')">
            {{ workOrder?.typeCode ? t(`mes.workOrder.typeCode${workOrder.typeCode}`) : '-' }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.priority')">
            {{ workOrder?.priority ? t(`mes.workOrder.priority${workOrder.priority}`) : '-' }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.completionRate')">
            {{ workOrder?.completionRate ? `${workOrder.completionRate}%` : '0%' }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.workshopId')">
            {{ workOrder?.workshopId || '-' }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.processRouteId')">
            {{ workOrder?.processRouteId || '-' }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.plannedStartTime')">
            {{ formatDateTime(workOrder?.plannedStartTime) }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.plannedEndTime')">
            {{ formatDateTime(workOrder?.plannedEndTime) }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.actualStartTime')">
            {{ formatDateTime(workOrder?.actualStartTime) }}
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.workOrder.actualEndTime')">
            {{ formatDateTime(workOrder?.actualEndTime) }}
          </el-descriptions-item>
        </el-descriptions>

        <div class="action-buttons">
          <el-button
            v-if="canRelease"
            type="primary"
            @click="handleRelease"
          >
            {{ t('mes.workOrder.release') }}
          </el-button>
          <el-button
            v-if="canStart"
            type="success"
            @click="handleStart"
          >
            {{ t('mes.workOrder.start') }}
          </el-button>
          <el-button
            v-if="canPause"
            type="warning"
            @click="handlePause"
          >
            {{ t('mes.workOrder.pause') }}
          </el-button>
          <el-button
            v-if="canResume"
            type="success"
            @click="handleResume"
          >
            {{ t('mes.workOrder.resume') }}
          </el-button>
          <el-button
            v-if="canComplete"
            type="success"
            @click="handleComplete"
          >
            {{ t('mes.workOrder.complete') }}
          </el-button>
          <el-button
            v-if="canCancel"
            type="danger"
            @click="handleCancel"
          >
            {{ t('mes.workOrder.cancelAction') }}
          </el-button>
          <el-button
            v-if="canSplit"
            type="info"
            @click="handleSplit"
          >
            {{ t('mes.workOrder.split') }}
          </el-button>
          <el-button
            v-if="canUpdate"
            type="primary"
            @click="handleUpdate"
          >
            {{ t('common.edit') }}
          </el-button>
        </div>

        <div v-if="childOrders.length > 0" class="child-orders">
          <h3>{{ t('mes.workOrder.childOrders') }}</h3>
          <el-table :data="childOrders" border style="width: 100%">
            <el-table-column :label="t('common.id')" prop="id" width="80" />
            <el-table-column :label="t('mes.workOrder.workOrderNo')" prop="workOrderNo" min-width="120" />
            <el-table-column :label="t('mes.workOrder.quantity')" prop="quantity" width="100" />
            <el-table-column :label="t('mes.workOrder.status')" prop="status" width="120">
              <template #default="{ row }">
                <el-tag :type="getStatusType(row.status)">
                  {{ t(`mes.workOrder.status${row.status}`) }}
                </el-tag>
              </template>
            </el-table-column>
          </el-table>
        </div>
      </div>
    </el-card>

    <el-dialog v-model="splitDialogVisible" :title="t('mes.workOrder.split')" width="min(400px, calc(100vw - 32px))">
      <el-form :model="splitForm" label-width="100px">
        <el-form-item :label="t('mes.workOrder.splitRule')">
          <el-select v-model="splitForm.ruleId" :placeholder="t('mes.workOrder.splitRulePlaceholder')">
            <el-option
              v-for="rule in splitRules"
              :key="rule.id"
              :value="rule.id"
              :label="`${rule.ruleName} (${t(`mes.workOrder.splitType${rule.splitType}`)})${rule.bomId ? ` · BOM ${rule.bomId}` : ''}`"
            />
          </el-select>
        </el-form-item>
        <el-form-item
          v-if="selectedSplitRule?.splitType === 'MANUAL'"
          :label="t('mes.workOrder.splitQuantities')"
        >
          <el-input
            v-model="splitForm.quantities"
            :placeholder="t('mes.workOrder.splitQuantitiesPlaceholder')"
          />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="splitDialogVisible = false">{{ t('mes.workOrder.cancel') }}</el-button>
        <el-button type="primary" :loading="splitLoading" @click="confirmSplit">{{ t('common.confirm') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="cancelDialogVisible" :title="t('mes.workOrder.cancelAction')" width="min(400px, calc(100vw - 32px))">
      <el-form :model="cancelForm" label-width="100px">
        <el-form-item :label="t('mes.workOrder.cancelReason')">
          <el-input
            v-model="cancelForm.reason"
            type="textarea"
            :placeholder="t('mes.workOrder.cancelReasonPlaceholder')"
          />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="cancelDialogVisible = false">{{ t('mes.workOrder.cancel') }}</el-button>
        <el-button type="primary" @click="confirmCancel">{{ t('common.confirm') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { ElMessage, ElMessageBox } from 'element-plus'
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter, useRoute } from 'vue-router'
import {
  getWorkOrderByIdAPI,
  releaseWorkOrderAPI,
  startWorkOrderAPI,
  pauseWorkOrderAPI,
  resumeWorkOrderAPI,
  completeWorkOrderAPI,
  cancelWorkOrderAPI,
  splitWorkOrderAPI,
  getWorkOrderSplitRulesAPI,
  getChildWorkOrdersAPI,
  type WorkOrder,
  type WorkOrderSplitRule
} from '@/apis/workOrder'

const { t } = useI18n()
const router = useRouter()
const route = useRoute()

const loading = ref(false)
const workOrder = ref<WorkOrder | null>(null)
const childOrders = ref<WorkOrder[]>([])
let disposed = false
let loadRequestId = 0

const splitDialogVisible = ref(false)
const splitRules = ref<WorkOrderSplitRule[]>([])
const splitRulesLoading = ref(false)
const splitLoading = ref(false)
const splitForm = ref({
  ruleId: undefined as number | undefined,
  quantities: '',
})
const selectedSplitRule = computed(() =>
  splitRules.value.find(rule => rule.id === splitForm.value.ruleId)
)
const cancelDialogVisible = ref(false)
const cancelForm = ref({
  reason: '',
})

const canRelease = computed(() => workOrder.value?.status === 'DRAFT')
const canStart = computed(() => workOrder.value?.status === 'RELEASED')
const canPause = computed(() => workOrder.value?.status === 'IN_PROGRESS')
const canResume = computed(() => workOrder.value?.status === 'PAUSED')
const canComplete = computed(() => ['RELEASED', 'IN_PROGRESS'].includes(workOrder.value?.status || ''))
const canCancel = computed(() => ['DRAFT', 'RELEASED', 'IN_PROGRESS', 'PAUSED'].includes(workOrder.value?.status || ''))
const canSplit = computed(() => workOrder.value?.status === 'DRAFT')
const canUpdate = computed(() => ['DRAFT'].includes(workOrder.value?.status || ''))

const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
  const typeMap: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    DRAFT: 'info',
    RELEASED: 'warning',
    IN_PROGRESS: 'primary',
    PAUSED: 'warning',
    COMPLETED: 'success',
    CANCELLED: 'info',
  }
  return typeMap[status] || 'info'
}

const formatDateTime = (dateStr?: string) => {
  if (!dateStr) return '-'
  const date = new Date(dateStr)
  return date.toLocaleString()
}

const loadChildOrders = async (workOrderId: number, isCurrent: () => boolean) => {
  const childResponse = await getChildWorkOrdersAPI(workOrderId)
  if (isCurrent()) childOrders.value = childResponse.data || []
}

const getRouteWorkOrderId = () => {
  const routeId = Array.isArray(route.query.id) ? route.query.id[0] : route.query.id
  return typeof routeId === 'string' && /^\d+$/.test(routeId) ? Number(routeId) : NaN
}

const applyWorkOrderDetail = async (
  data: Awaited<ReturnType<typeof getWorkOrderByIdAPI>>['data'],
  isCurrent: () => boolean
) => {
  workOrder.value = data || null
  childOrders.value = []
  if (workOrder.value?.id) await loadChildOrders(workOrder.value.id, isCurrent)
}

const reportWorkOrderLoadFailure = (error: unknown) => {
  console.error('Failed to load work order detail:', error)
  ElMessage.error(t('mes.workOrder.loadFailed'))
}

const loadData = async () => {
  const id = getRouteWorkOrderId()
  if (!Number.isSafeInteger(id) || id <= 0) return handleBack()
  const requestId = ++loadRequestId
  const isCurrent = () => !disposed && requestId === loadRequestId
  loading.value = true
  try {
    const response = await getWorkOrderByIdAPI(id)
    if (isCurrent()) await applyWorkOrderDetail(response.data, isCurrent)
  } catch (error: unknown) {
    if (isCurrent()) reportWorkOrderLoadFailure(error)
  } finally {
    if (isCurrent()) loading.value = false
  }
}

const runWorkOrderAction = async (
  action: (id: number) => Promise<unknown>,
  successKey: string,
  failureKey: string,
) => {
  const id = workOrder.value?.id
  if (!id) return
  try {
    await action(id)
    ElMessage.success(t(successKey))
    await loadData()
  } catch (error: unknown) {
    console.error('Failed to update work order:', error)
    ElMessage.error(t(failureKey))
  }
}

const handleRelease = () => runWorkOrderAction(releaseWorkOrderAPI, 'mes.workOrder.releaseSuccess', 'mes.workOrder.releaseFailed')
const handleStart = () => runWorkOrderAction(startWorkOrderAPI, 'mes.workOrder.startSuccess', 'mes.workOrder.startFailed')
const handlePause = () => runWorkOrderAction(pauseWorkOrderAPI, 'mes.workOrder.pauseSuccess', 'mes.workOrder.pauseFailed')
const handleResume = () => runWorkOrderAction(resumeWorkOrderAPI, 'mes.workOrder.resumeSuccess', 'mes.workOrder.resumeFailed')
const handleComplete = () => runWorkOrderAction(completeWorkOrderAPI, 'mes.workOrder.completeSuccess', 'mes.workOrder.completeFailed')

const handleCancel = () => {
  cancelForm.value.reason = ''
  cancelDialogVisible.value = true
}

const confirmCancel = async () => {
  try {
    const id = workOrder.value?.id
    if (!id) return
    await cancelWorkOrderAPI(id, { reason: cancelForm.value.reason })
    ElMessage.success(t('mes.workOrder.cancelSuccess'))
    cancelDialogVisible.value = false
    loadData()
  } catch (error: unknown) {
    console.error('Failed to cancel work order:', error)
    ElMessage.error(t('mes.workOrder.cancelFailed'))
  }
}

const handleSplit = async () => {
  if (splitRulesLoading.value) return
  splitRulesLoading.value = true
  try {
    const response = await getWorkOrderSplitRulesAPI()
    splitRules.value = (response.data ?? []).filter(rule => rule.enabled && (rule.splitType !== 'BY_BOM' || Boolean(rule.bomId)))
    const firstRule = splitRules.value[0]
    if (!firstRule) return ElMessage.warning(t('mes.workOrder.splitRulesUnavailable'))
    splitForm.value = { ruleId: firstRule.id, quantities: '' }
    splitDialogVisible.value = true
  } catch (error: unknown) {
    console.error('Failed to load work-order split rules:', error)
    ElMessage.error(t('mes.workOrder.loadSplitRulesFailed'))
  } finally {
    splitRulesLoading.value = false
  }
}

const parseManualQuantities = () => {
  const quantities = splitForm.value.quantities.split(',').map(value => Number(value.trim()))
  const total = workOrder.value?.quantity
  const sum = quantities.reduce((value, quantity) => value + quantity, 0)
  if (!total || quantities.length < 2 ||
      quantities.some(quantity => !Number.isSafeInteger(quantity) || quantity <= 0) || sum !== total) {
    ElMessage.warning(t('mes.workOrder.splitQuantitiesInvalid'))
    return null
  }
  return quantities
}

const buildSplitRequest = () => {
  const rule = selectedSplitRule.value
  if (!rule) {
    ElMessage.warning(t('mes.workOrder.splitRulePlaceholder'))
    return null
  }
  if (rule.splitType !== 'MANUAL') return { splitRuleId: rule.id }
  const quantities = parseManualQuantities()
  return quantities ? { splitRuleId: rule.id, quantities } : null
}

const confirmSplit = async () => {
  if (splitLoading.value) return
  const id = workOrder.value?.id
  const request = buildSplitRequest()
  if (!id || !request) return
  splitLoading.value = true
  try {
    await splitWorkOrderAPI(id, request)
    ElMessage.success(t('mes.workOrder.splitSuccess'))
    splitDialogVisible.value = false
    await loadData()
  } catch (error: unknown) {
    console.error('Failed to split work order:', error)
    ElMessage.error(t('mes.workOrder.splitFailed'))
  } finally {
    splitLoading.value = false
  }
}

const handleUpdate = () => {
  router.push({ name: 'workOrderForm', query: { id: workOrder.value?.id } })
}

const handleBack = () => {
  router.push({ name: 'workOrder' })
}

onMounted(() => {
  loadData()
})

onBeforeUnmount(() => {
  disposed = true
  loadRequestId += 1
})
</script>

<style scoped>
.detail-card {
  max-width: 1200px;
  margin: 0 auto;
}
.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 18px;
  font-weight: bold;
}
.detail-content {
  padding: 20px;
}
.action-buttons {
  margin-top: 20px;
  padding-top: 20px;
  border-top: 1px solid #ebeef5;
}
.action-buttons .el-button {
  margin-right: 10px;
  margin-bottom: 10px;
}
.child-orders {
  margin-top: 30px;
}
.child-orders h3 {
  margin-bottom: 15px;
  font-size: 16px;
  color: #303133;
}
@media (max-width: 767px) {
  .detail-content {
    padding: 12px;
  }
  .card-header {
    flex-wrap: wrap;
    gap: 10px;
  }
  .action-buttons {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .action-buttons .el-button {
    margin: 0;
  }
  :deep(.el-descriptions__body .el-descriptions__table) {
    table-layout: fixed;
  }
}
</style>
