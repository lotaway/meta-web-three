import { ref, onMounted, onBeforeUnmount } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  getDevicesAPI, registerDeviceAPI, updateDeviceStatusAPI,
  getWorkshopsAPI, createWorkshopAPI,
  getProductionLinesAPI, createProductionLineAPI,
  getActiveAlertsAPI, acknowledgeAlertAPI, resolveAlertAPI, createAlertAPI,
  getStatsSummaryAPI,
  getAlertRulesAPI, createAlertRuleAPI, updateAlertRuleAPI,
  enableAlertRuleAPI, disableAlertRuleAPI, deleteAlertRuleAPI,
  type DigitalTwinDevice, type StatsSummary,
  type Workshop, type ProductionLine, type Alert, type AlertRule, type AlertRuleForm,
} from '@/apis/digitalTwin'
import { useI18n } from 'vue-i18n'
import { useDigitalTwinEvents } from '@/composables/useDigitalTwinEvents'

export const useDigitalTwinManagement = () => {
const { t } = useI18n()

const activeTab = ref('dashboard')
const loading = ref(false)
let disposed = false
let refreshRequestId = 0
const requestIds = {
  stats: 0,
  devices: 0,
  workshops: 0,
  lines: 0,
  alerts: 0,
  rules: 0,
}

const stats = ref<StatsSummary>({ onlineDeviceCount: 0, activeAlertCount: 0, averageEfficiency: 0 })
const loadStats = async () => {
  const requestId = ++requestIds.stats
  try {
    const res = await getStatsSummaryAPI()
    if (!disposed && requestId === requestIds.stats) stats.value = res.data
  } catch (error: unknown) {
    if (!disposed && requestId === requestIds.stats) {
      console.error('[loadStats]', error)
      ElMessage.error(t('common.loadFailed'))
    }
  }
}

const devices = ref<DigitalTwinDevice[]>([])
const loadDevices = async () => {
  const requestId = ++requestIds.devices
  try {
    const res = await getDevicesAPI()
    if (!disposed && requestId === requestIds.devices) devices.value = res.data ?? []
  } catch (error: unknown) {
    if (!disposed && requestId === requestIds.devices) {
      console.error('[loadDevices]', error)
      ElMessage.error(t('common.loadFailed'))
    }
  }
}
const deviceDialog = ref(false)
const deviceForm = ref({ deviceCode: '', deviceName: '', deviceType: 'CNC', workshopId: '', productionLineId: '' })

const createDevice = async () => {
  try {
    await registerDeviceAPI(deviceForm.value)
    ElMessage.success(t('digitalTwinMessages.registerDeviceSuccess'))
    deviceDialog.value = false
    if (!wsConnected.value) await loadDevices()
  } catch (error: unknown) { console.error(error); ElMessage.error(t('digitalTwinMessages.registerDeviceFailed')) }
}

const updateStatus = async (code: string, status: string) => {
  try {
    await updateDeviceStatusAPI(code, status)
    ElMessage.success(t('digitalTwinMessages.statusUpdated'))
    if (!wsConnected.value) await Promise.all([loadDevices(), loadStats()])
  } catch (error: unknown) { console.error(error); ElMessage.error(t('digitalTwinMessages.updateStatusFailed')) }
}

const workshops = ref<Workshop[]>([])
const loadWorkshops = async () => {
  const requestId = ++requestIds.workshops
  try {
    const res = await getWorkshopsAPI()
    if (!disposed && requestId === requestIds.workshops) workshops.value = res.data ?? []
  } catch (error: unknown) {
    if (!disposed && requestId === requestIds.workshops) {
      console.error('[loadWorkshops]', error)
      ElMessage.error(t('common.loadFailed'))
    }
  }
}
const workshopDialog = ref(false)
const workshopForm = ref({ workshopCode: '', workshopName: '', description: '' })
const createWs = async () => {
  try {
    await createWorkshopAPI(workshopForm.value)
    ElMessage.success(t('digitalTwinMessages.workshopCreated'))
    workshopDialog.value = false
    if (!wsConnected.value) loadWorkshops()
  } catch (error: unknown) { console.error(error); ElMessage.error(t('digitalTwinMessages.createWorkshopFailed')) }
}

const lines = ref<ProductionLine[]>([])
const loadLines = async () => {
  const requestId = ++requestIds.lines
  try {
    const res = await getProductionLinesAPI()
    if (!disposed && requestId === requestIds.lines) lines.value = res.data ?? []
  } catch (error: unknown) {
    if (!disposed && requestId === requestIds.lines) {
      console.error('[loadLines]', error)
      ElMessage.error(t('common.loadFailed'))
    }
  }
}
const lineDialog = ref(false)
const lineForm = ref({ lineCode: '', lineName: '', workshopId: '', capacity: 10 })
const createPl = async () => {
  try {
    await createProductionLineAPI(lineForm.value)
    ElMessage.success(t('digitalTwinMessages.productionLineCreated'))
    lineDialog.value = false
    if (!wsConnected.value) loadLines()
  } catch (error: unknown) { console.error(error); ElMessage.error(t('digitalTwinMessages.createProductionLineFailed')) }
}

const alerts = ref<Alert[]>([])
const loadAlerts = async () => {
  const requestId = ++requestIds.alerts
  try {
    const res = await getActiveAlertsAPI()
    if (!disposed && requestId === requestIds.alerts) alerts.value = res.data ?? []
  } catch (error: unknown) {
    if (!disposed && requestId === requestIds.alerts) {
      console.error('[loadAlerts]', error)
      ElMessage.error(t('common.loadFailed'))
    }
  }
}
const { connected: wsConnected } = useDigitalTwinEvents(devices, workshops, lines, alerts, stats)
const alertDialog = ref(false)
const alertForm = ref({ deviceCode: '', workshopId: '', level: 'WARNING', type: 'PRODUCTION', title: '', description: '' })
const createAlert = async () => {
  try {
    await createAlertAPI(alertForm.value)
    ElMessage.success(t('digitalTwinMessages.alertCreated'))
    alertDialog.value = false
    if (!wsConnected.value) await Promise.all([loadAlerts(), loadStats()])
  } catch (error: unknown) { console.error(error); ElMessage.error(t('digitalTwinMessages.createAlertFailed')) }
}
const promptRequiredValue = async (message: string, title: string) => {
  const { value } = await ElMessageBox.prompt(message, title)
  return value.trim()
}

const ackAlert = async (id: number) => {
  try {
    const acknowledgedBy = await promptRequiredValue(t('digitalTwinMessages.enterName'), t('digitalTwinMessages.acknowledgeTitle'))
    if (!acknowledgedBy) return
    await acknowledgeAlertAPI(id, acknowledgedBy)
    ElMessage.success(t('message.operationSuccess'))
    if (!wsConnected.value) await Promise.all([loadAlerts(), loadStats()])
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to acknowledge digital twin alert:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

const resolveAlert = async (id: number) => {
  try {
    const solution = await promptRequiredValue(t('digitalTwinMessages.enterSolution'), t('digitalTwinMessages.resolveTitle'))
    if (!solution) return
    const resolvedBy = await promptRequiredValue(t('digitalTwinMessages.enterResolverName'), t('digitalTwinMessages.resolveTitle'))
    if (!resolvedBy) return
    await resolveAlertAPI(id, solution, resolvedBy)
    ElMessage.success(t('message.operationSuccess'))
    if (!wsConnected.value) await Promise.all([loadAlerts(), loadStats()])
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to resolve digital twin alert:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

const rules = ref<AlertRule[]>([])
const loadRules = async () => {
  const requestId = ++requestIds.rules
  try {
    const res = await getAlertRulesAPI()
    if (!disposed && requestId === requestIds.rules) rules.value = res.data ?? []
  } catch (error: unknown) {
    if (!disposed && requestId === requestIds.rules) {
      console.error('[loadRules]', error)
      ElMessage.error(t('common.loadFailed'))
    }
  }
}
const ruleDialog = ref(false)
const ruleForm = ref<AlertRuleForm>({
  ruleCode: '', ruleName: '', description: '', deviceType: '', deviceCode: '',
  workshopId: '', metricType: 'TEMPERATURE', operator: 'GT', thresholdValue: 80,
  durationSeconds: 60, level: 'WARNING', alertType: 'PRODUCTION',
  titleTemplate: '', descriptionTemplate: '', enabled: true,
})
const editRuleId = ref<number | undefined>(undefined)

const openRuleForm = (rule?: AlertRule) => {
  editRuleId.value = rule?.id
  ruleForm.value = rule ? { ...rule } : {
    ruleCode: '', ruleName: '', description: '', deviceType: '', deviceCode: '',
    workshopId: '', metricType: 'TEMPERATURE', operator: 'GT', thresholdValue: 80,
    durationSeconds: 60, level: 'WARNING', alertType: 'PRODUCTION',
    titleTemplate: '', descriptionTemplate: '', enabled: true,
  }
  ruleDialog.value = true
}

const saveRule = async () => {
  try {
    if (editRuleId.value) {
      await updateAlertRuleAPI(editRuleId.value, ruleForm.value)
    } else {
      await createAlertRuleAPI(ruleForm.value)
    }
    ElMessage.success(t('digitalTwinMessages.ruleSaved'))
    ruleDialog.value = false
    loadRules()
  } catch (error: unknown) { console.error(error); ElMessage.error(t('digitalTwinMessages.saveRuleFailed')) }
}

const toggleRule = async (id: number, enable: boolean) => {
  try {
    if (enable) await enableAlertRuleAPI(id)
    else await disableAlertRuleAPI(id)
    ElMessage.success(t(enable ? 'digitalTwinMessages.ruleEnabled' : 'digitalTwinMessages.ruleDisabled'))
    loadRules()
  } catch (error: unknown) { console.error(error); ElMessage.error(t('digitalTwinMessages.toggleRuleFailed')) }
}

const removeRule = async (id: number) => {
  try {
    await ElMessageBox.confirm(t('digitalTwinMessages.deleteRuleConfirm'), t('common.confirm'), { type: 'warning' })
    await deleteAlertRuleAPI(id)
    ElMessage.success(t('digitalTwinMessages.ruleDeleted'))
    loadRules()
  } catch (e: unknown) { if (e !== 'cancel') { console.error(e); ElMessage.error(t('message.operationFailed')) } }
}

const refreshAll = async () => {
  const requestId = ++refreshRequestId
  loading.value = true
  try {
    await Promise.all([loadStats(), loadDevices(), loadWorkshops(), loadLines(), loadAlerts(), loadRules()])
  } finally {
    if (!disposed && requestId === refreshRequestId) loading.value = false
  }
}

onMounted(refreshAll)

onBeforeUnmount(() => {
  disposed = true
  refreshRequestId += 1
  Object.keys(requestIds).forEach(key => {
    requestIds[key as keyof typeof requestIds] += 1
  })
})

const statusTag = (s?: string): 'success' | 'warning' | 'danger' | 'info' => {
  const m: Record<string, 'success' | 'warning' | 'danger' | 'info'> = { RUNNING: 'success', IDLE: 'info', MAINTENANCE: 'warning', ERROR: 'danger', OFFLINE: 'danger' }
  return m[s || ''] || 'info'
}
const levelTag = (l?: string): 'success' | 'warning' | 'danger' | 'info' => {
  const m: Record<string, 'success' | 'warning' | 'danger' | 'info'> = { INFO: 'info', WARNING: 'warning', ERROR: 'danger', CRITICAL: 'danger' }
  return m[l || ''] || 'info'
}

  return {
    t,
    activeTab,
    loading,
    stats,
    devices,
    deviceDialog,
    deviceForm,
    createDevice,
    updateStatus,
    workshops,
    workshopDialog,
    workshopForm,
    createWs,
    lines,
    lineDialog,
    lineForm,
    createPl,
    alerts,
    alertDialog,
    alertForm,
    createAlert,
    ackAlert,
    resolveAlert,
    rules,
    ruleDialog,
    ruleForm,
    editRuleId,
    openRuleForm,
    saveRule,
    toggleRule,
    removeRule,
    refreshAll,
    statusTag,
    levelTag,
    wsConnected
  }

}
