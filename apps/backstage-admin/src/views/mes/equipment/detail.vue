<template>
  <div class="equipment-detail-container">
    <el-card v-loading="loading">
      <template #header>
        <div class="header-row">
          <span>{{ t('mes.equipment.detail.title') }}</span>
          <el-button @click="handleBack">{{ t('mes.equipment.detail.back') }}</el-button>
        </div>
      </template>
      
      <el-descriptions :column="2" border v-if="equipment">
        <el-descriptions-item :label="t('mes.equipment.equipmentCode')">{{ equipment.equipmentCode }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.equipmentName')">{{ equipment.equipmentName }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.equipmentType')">{{ equipment.equipmentTypeCode }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.status')">
          <el-tag :type="getStatusType(equipment.status)">{{ getStatusText(equipment.status) }}</el-tag>
        </el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.workshopId')">{{ equipment.workshopId }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.workstationId')">{{ equipment.workstationId }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.detail.currentPosition')">
          X: {{ equipment.positionX }}, Y: {{ equipment.positionY }}, Z: {{ equipment.positionZ }}
        </el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.ipAddress')">{{ equipment.ipAddress }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.macAddress')">{{ equipment.macAddress }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.digitalTwin')">{{ equipment.digitalTwinDeviceCode || '-' }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.todayOutput')">{{ equipment.todayOutput }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.oee')">
          {{ equipment.utilizationRate?.toFixed(2) }}%
        </el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.runningTime')">{{ formatDuration(equipment.totalRunningSeconds) }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.idleTime')">{{ formatDuration(equipment.totalIdleSeconds) }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.downtime')">{{ formatDuration(equipment.totalDowntimeSeconds) }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.currentTask')">{{ equipment.currentTaskNo || '-' }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.lastMaintenance')">{{ equipment.lastMaintenanceTime || '-' }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.nextMaintenance')">{{ equipment.nextMaintenanceTime || '-' }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.lastHeartbeat')">{{ equipment.lastHeartbeat || '-' }}</el-descriptions-item>
        <el-descriptions-item :label="t('mes.equipment.createdAt')">{{ equipment.createdAt }}</el-descriptions-item>
      </el-descriptions>
      
      <el-divider />
      
      <div class="action-buttons">
        <el-button type="primary" @click="handleEdit" v-if="equipment">{{ t('mes.equipment.detail.edit') }}</el-button>
        <el-button type="success" @click="handleStartTask" v-if="equipment?.status === 'IDLE'">{{ t('mes.equipment.detail.startTask') }}</el-button>
        <el-button type="info" @click="handleCompleteTask" v-if="equipment?.status === 'RUNNING'">{{ t('mes.equipment.detail.completeTask') }}</el-button>
        <el-button type="warning" @click="handleReportBreakdown" v-if="equipment?.status === 'RUNNING'">{{ t('mes.equipment.detail.reportBreakdown') }}</el-button>
        <el-button type="danger" @click="handleRepair" v-if="equipment?.status === 'BREAKDOWN'">{{ t('mes.equipment.detail.repair') }}</el-button>
        <el-button @click="handleStartMaintenance" v-if="equipment?.status === 'IDLE'">{{ t('mes.equipment.detail.startMaintenance') }}</el-button>
        <el-button @click="handleCompleteMaintenance" v-if="equipment?.status === 'MAINTENANCE'">{{ t('mes.equipment.detail.completeMaintenance') }}</el-button>
      </div>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, computed } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { Equipment } from '@/apis/equipment'
import { 
  getEquipmentByIdAPI,
  startTaskAPI,
  completeTaskAPI,
  reportBreakdownAPI,
  repairEquipmentAPI,
  startMaintenanceAPI,
  completeMaintenanceAPI
} from '@/apis/equipment'

const { t } = useI18n()
const router = useRouter()
const route = useRoute()
const loading = ref(false)
const equipment = ref<Equipment | null>(null)
const equipmentId = computed(() => {
  const value = route.query.id
  if (typeof value !== 'string' || !/^\d+$/.test(value)) return null
  const id = Number(value)
  return Number.isSafeInteger(id) && id > 0 ? id : null
})
let disposed = false

const loadData = async () => {
  const id = equipmentId.value
  if (!id) {
    ElMessage.error(t('message.operationFailed'))
    router.back()
    return
  }
  loading.value = true
  try {
    const res = await getEquipmentByIdAPI(id)
    if (!disposed) equipment.value = res.data
  } catch (error: unknown) {
    if (!disposed) {
      console.error('Failed to load equipment detail:', error)
      ElMessage.error(t('mes.equipment.detail.loadError'))
    }
  } finally {
    if (!disposed) loading.value = false
  }
}

const getEquipmentId = () => {
  const id = equipment.value?.id
  if (typeof id === 'number' && Number.isSafeInteger(id) && id > 0) return id
  ElMessage.error(t('message.operationFailed'))
  return null
}

const handleEdit = () => {
  const id = getEquipmentId()
  if (!id) return
  router.push({ path: '/mes/equipment/form', query: { id } })
}

const confirmEquipmentAction = async (message: string, errorMessage: string) => {
  try {
    await ElMessageBox.confirm(message, t('common.warning'), { type: 'warning' })
    return true
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm equipment action:', error)
      ElMessage.error(errorMessage)
    }
    return false
  }
}

const executeEquipmentAction = async (
  id: number,
  action: (id: number) => Promise<{ data: Equipment }>,
  successMessage: string,
  errorMessage: string
) => {
  try {
    const response = await action(id)
    if (disposed) return
    equipment.value = response.data
    ElMessage.success(successMessage)
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to perform equipment action:', error)
    ElMessage.error(errorMessage)
  }
}

const runEquipmentAction = async (
  action: (id: number) => Promise<{ data: Equipment }>,
  successMessage: string,
  errorMessage: string,
  confirmMessage?: string
) => {
  if (disposed) return
  const id = getEquipmentId()
  if (!id) return
  if (confirmMessage && !(await confirmEquipmentAction(confirmMessage, errorMessage))) return
  await executeEquipmentAction(id, action, successMessage, errorMessage)
}

const promptEquipmentTaskNumber = async () => {
  const result = await ElMessageBox.prompt(t('mes.equipment.detail.enterTaskNo'), t('mes.equipment.detail.startTaskTitle'), {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    inputPattern: /.+/,
    inputErrorMessage: t('mes.equipment.detail.enterTaskNo')
  })
  return result.value
}

const handleStartTask = async () => {
  const id = getEquipmentId()
  if (!id) return
  try {
    const taskNo = await promptEquipmentTaskNumber()
    if (!taskNo) return
    await runEquipmentAction(equipmentId => startTaskAPI(equipmentId, taskNo), t('mes.equipment.detail.taskStarted'), t('mes.equipment.detail.taskStartFailed'))
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to start equipment task:', error)
    ElMessage.error(t('mes.equipment.detail.taskStartFailed'))
  }
}

const handleCompleteTask = () => runEquipmentAction(
  completeTaskAPI,
  t('mes.equipment.detail.taskCompleted'),
  t('mes.equipment.detail.taskCompleteFailed'),
  t('mes.equipment.detail.confirmCompleteTask')
)

const handleReportBreakdown = () => runEquipmentAction(
  reportBreakdownAPI,
  t('mes.equipment.detail.breakdownReported'),
  t('mes.equipment.detail.breakdownReportFailed'),
  t('mes.equipment.detail.confirmBreakdown')
)

const handleRepair = () => runEquipmentAction(
  repairEquipmentAPI,
  t('mes.equipment.detail.repairCompleted'),
  t('mes.equipment.detail.repairFailed'),
  t('mes.equipment.detail.confirmRepair')
)

const handleStartMaintenance = () => runEquipmentAction(
  startMaintenanceAPI,
  t('mes.equipment.detail.maintenanceStarted'),
  t('mes.equipment.detail.maintenanceStartFailed'),
  t('mes.equipment.detail.confirmMaintenance')
)

const handleCompleteMaintenance = () => runEquipmentAction(
  completeMaintenanceAPI,
  t('mes.equipment.detail.maintenanceCompleted'),
  t('mes.equipment.detail.maintenanceCompleteFailed'),
  t('mes.equipment.detail.confirmCompleteMaintenance')
)

const handleBack = () => {
  router.back()
}

const getStatusType = (status?: string): 'success' | 'warning' | 'danger' | 'info' | undefined => {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | undefined> = {
    IDLE: 'info',
    RUNNING: 'success',
    BREAKDOWN: 'danger',
    MAINTENANCE: 'warning',
    OFFLINE: 'info',
    ONLINE: 'success',
    WARNING: 'warning',
    ERROR: 'danger'
  }
  return map[status || ''] || 'info'
}

const getStatusText = (status?: string) => {
  const map: Record<string, string> = {
    IDLE: t('mes.equipment.statusIdle'),
    RUNNING: t('mes.equipment.statusRunning'),
    BREAKDOWN: t('mes.equipment.statusBreakdown'),
    MAINTENANCE: t('mes.equipment.statusMaintenance'),
    OFFLINE: t('mes.equipment.statusOffline'),
    ONLINE: t('mes.equipment.statusOnline'),
    WARNING: t('mes.equipment.statusWarning'),
    ERROR: t('mes.equipment.statusError')
  }
  return map[status || ''] || status
}

const formatDuration = (seconds?: number) => {
  if (!seconds) return `0${t('mes.equipment.timeFormat.minutes')}`
  const hours = Math.floor(seconds / 3600)
  const minutes = Math.floor((seconds % 3600) / 60)
  const secs = seconds % 60
  return `${hours}${t('mes.equipment.timeFormat.hours')}${minutes}${t('mes.equipment.timeFormat.minutes')}${secs}${t('mes.equipment.timeFormat.seconds')}`
}

onMounted(() => {
  void loadData()
})

onBeforeUnmount(() => {
  disposed = true
})
</script>

<style scoped>
.equipment-detail-container {
  padding: 20px;
}

.header-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.action-buttons {
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
}
</style>