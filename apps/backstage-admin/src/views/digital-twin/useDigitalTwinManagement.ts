import { ref, onMounted, onBeforeUnmount, type Ref } from 'vue'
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
  type Workshop, type ProductionLine, type Alert, type AlertRule, type AlertRuleForm
} from '@/apis/digitalTwin'
import { useI18n } from 'vue-i18n'
import { useDigitalTwinEvents } from '@/composables/useDigitalTwinEvents'

type DisposedRef = Ref<boolean>
type Translate = ReturnType<typeof useI18n>['t']
type Action = () => Promise<unknown>

function useDashboardState() {
  const activeTab = ref('dashboard')
  const loading = ref(false)
  const stats = ref<StatsSummary>({ onlineDeviceCount: 0, activeAlertCount: 0, averageEfficiency: 0 })
  return { activeTab, loading, stats }
}

function useDeviceState() {
  const devices = ref<DigitalTwinDevice[]>([])
  const deviceDialog = ref(false)
  const deviceForm = ref({ deviceCode: '', deviceName: '', deviceType: 'CNC', workshopId: '', productionLineId: '' })
  return { devices, deviceDialog, deviceForm }
}

function useWorkshopState() {
  const workshops = ref<Workshop[]>([])
  const workshopDialog = ref(false)
  const workshopForm = ref({ workshopCode: '', workshopName: '', description: '' })
  return { workshops, workshopDialog, workshopForm }
}

function useProductionLineState() {
  const lines = ref<ProductionLine[]>([])
  const lineDialog = ref(false)
  const lineForm = ref({ lineCode: '', lineName: '', workshopId: '', capacity: 10 })
  return { lines, lineDialog, lineForm }
}

function useAlertState() {
  const alerts = ref<Alert[]>([])
  const alertDialog = ref(false)
  const alertForm = ref({ deviceCode: '', workshopId: '', level: 'WARNING', type: 'PRODUCTION', title: '', description: '' })
  return { alerts, alertDialog, alertForm }
}

function useRuleState() {
  const rules = ref<AlertRule[]>([])
  const ruleDialog = ref(false)
  const ruleForm = ref<AlertRuleForm>({
    ruleCode: '', ruleName: '', description: '', deviceType: '', deviceCode: '',
    workshopId: '', metricType: 'TEMPERATURE', operator: 'GT', thresholdValue: 80,
    durationSeconds: 60, level: 'WARNING', alertType: 'PRODUCTION',
    titleTemplate: '', descriptionTemplate: '', enabled: true
  })
  const editRuleId = ref<number>()
  return { rules, ruleDialog, ruleForm, editRuleId }
}

function useDigitalTwinState() {
  return {
    ...useDashboardState(),
    ...useDeviceState(),
    ...useWorkshopState(),
    ...useProductionLineState(),
    ...useAlertState(),
    ...useRuleState()
  }
}

type DigitalTwinState = ReturnType<typeof useDigitalTwinState>

function reportDigitalTwinLoadFailure(error: unknown, operation: string, t: Translate) {
  console.error(operation, error)
  ElMessage.error(t('common.loadFailed'))
}

function useLatestDataLoader<T>(
  disposed: DisposedRef,
  request: () => Promise<{ data?: T | null }>,
  apply: (data: T | null | undefined) => void,
  operation: string,
  t: Translate
) {
  let requestId = 0
  return async () => {
    const currentRequestId = ++requestId
    try {
      const response = await request()
      if (!disposed.value && currentRequestId === requestId) apply(response.data)
    } catch (error: unknown) {
      if (!disposed.value && currentRequestId === requestId) reportDigitalTwinLoadFailure(error, operation, t)
    }
  }
}

function useDigitalTwinLoaders(disposed: DisposedRef, state: DigitalTwinState, t: Translate) {
  const loadStats = useLatestDataLoader(disposed, getStatsSummaryAPI, data => {
    if (data) state.stats.value = data
  }, '[loadStats]', t)
  const loadDevices = useLatestDataLoader(disposed, getDevicesAPI, data => {
    state.devices.value = data ?? []
  }, '[loadDevices]', t)
  const loadWorkshops = useLatestDataLoader(disposed, getWorkshopsAPI, data => {
    state.workshops.value = data ?? []
  }, '[loadWorkshops]', t)
  const loadLines = useLatestDataLoader(disposed, getProductionLinesAPI, data => {
    state.lines.value = data ?? []
  }, '[loadLines]', t)
  const loadAlerts = useLatestDataLoader(disposed, getActiveAlertsAPI, data => {
    state.alerts.value = data ?? []
  }, '[loadAlerts]', t)
  const loadRules = useLatestDataLoader(disposed, getAlertRulesAPI, data => {
    state.rules.value = data ?? []
  }, '[loadRules]', t)
  return { loadStats, loadDevices, loadWorkshops, loadLines, loadAlerts, loadRules }
}

function useDigitalTwinRefresh(disposed: DisposedRef, state: DigitalTwinState, loaders: ReturnType<typeof useDigitalTwinLoaders>) {
  let requestId = 0
  const refreshAll = async () => {
    const currentRequestId = ++requestId
    state.loading.value = true
    try {
      await Promise.all([
        loaders.loadStats(), loaders.loadDevices(), loaders.loadWorkshops(),
        loaders.loadLines(), loaders.loadAlerts(), loaders.loadRules()
      ])
    } finally {
      if (!disposed.value && currentRequestId === requestId) state.loading.value = false
    }
  }
  return refreshAll
}

function useDigitalTwinLifecycle(refreshAll: () => Promise<void>, disposed: DisposedRef) {
  onMounted(() => { void refreshAll() })
  onBeforeUnmount(() => { disposed.value = true })
}

function reportDigitalTwinActionFailure(error: unknown, messageKey: string, t: Translate) {
  console.error('Digital twin operation failed:', error)
  ElMessage.error(t(messageKey))
}

async function runDigitalTwinAction(action: Action, successKey: string, failureKey: string, t: Translate, afterSuccess: () => Promise<void> | void) {
  try {
    await action()
    ElMessage.success(t(successKey))
    await afterSuccess()
  } catch (error: unknown) {
    reportDigitalTwinActionFailure(error, failureKey, t)
  }
}

function useDeviceActions(state: DigitalTwinState, wsConnected: Ref<boolean>, loaders: ReturnType<typeof useDigitalTwinLoaders>, t: Translate) {
  const createDevice = () => runDigitalTwinAction(
    () => registerDeviceAPI(state.deviceForm.value),
    'digitalTwinMessages.registerDeviceSuccess',
    'digitalTwinMessages.registerDeviceFailed',
    t,
    async () => {
      state.deviceDialog.value = false
      if (!wsConnected.value) await loaders.loadDevices()
    }
  )
  const updateStatus = (code: string, status: string) => runDigitalTwinAction(
    () => updateDeviceStatusAPI(code, status),
    'digitalTwinMessages.statusUpdated',
    'digitalTwinMessages.updateStatusFailed',
    t,
    async () => {
      if (!wsConnected.value) await Promise.all([loaders.loadDevices(), loaders.loadStats()])
    }
  )
  return { createDevice, updateStatus }
}

function useWorkshopActions(state: DigitalTwinState, wsConnected: Ref<boolean>, loaders: ReturnType<typeof useDigitalTwinLoaders>, t: Translate) {
  const createWs = () => runDigitalTwinAction(
    () => createWorkshopAPI(state.workshopForm.value),
    'digitalTwinMessages.workshopCreated',
    'digitalTwinMessages.createWorkshopFailed',
    t,
    async () => {
      state.workshopDialog.value = false
      if (!wsConnected.value) await loaders.loadWorkshops()
    }
  )
  return { createWs }
}

function useProductionLineActions(state: DigitalTwinState, wsConnected: Ref<boolean>, loaders: ReturnType<typeof useDigitalTwinLoaders>, t: Translate) {
  const createPl = () => runDigitalTwinAction(
    () => createProductionLineAPI(state.lineForm.value),
    'digitalTwinMessages.productionLineCreated',
    'digitalTwinMessages.createProductionLineFailed',
    t,
    async () => {
      state.lineDialog.value = false
      if (!wsConnected.value) await loaders.loadLines()
    }
  )
  return { createPl }
}

async function promptRequiredValue(message: string, title: string) {
  const { value } = await ElMessageBox.prompt(message, title)
  return value.trim()
}

async function runAlertPromptAction(action: () => Promise<boolean>, successKey: string, t: Translate, wsConnected: Ref<boolean>, loaders: ReturnType<typeof useDigitalTwinLoaders>) {
  try {
    if (!await action()) return
    ElMessage.success(t(successKey))
    if (!wsConnected.value) await Promise.all([loaders.loadAlerts(), loaders.loadStats()])
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') reportDigitalTwinActionFailure(error, 'message.operationFailed', t)
  }
}

function useAlertActions(state: DigitalTwinState, wsConnected: Ref<boolean>, loaders: ReturnType<typeof useDigitalTwinLoaders>, t: Translate) {
  const createAlert = () => runDigitalTwinAction(
    () => createAlertAPI(state.alertForm.value),
    'digitalTwinMessages.alertCreated',
    'digitalTwinMessages.createAlertFailed',
    t,
    async () => {
      state.alertDialog.value = false
      if (!wsConnected.value) await Promise.all([loaders.loadAlerts(), loaders.loadStats()])
    }
  )
  const ackAlert = (id: number) => runAlertPromptAction(async () => {
    const acknowledgedBy = await promptRequiredValue(t('digitalTwinMessages.enterName'), t('digitalTwinMessages.acknowledgeTitle'))
    if (!acknowledgedBy) return false
    await acknowledgeAlertAPI(id, acknowledgedBy)
    return true
  }, 'message.operationSuccess', t, wsConnected, loaders)
  const resolveAlert = (id: number) => runAlertPromptAction(async () => {
    const solution = await promptRequiredValue(t('digitalTwinMessages.enterSolution'), t('digitalTwinMessages.resolveTitle'))
    if (!solution) return false
    const resolvedBy = await promptRequiredValue(t('digitalTwinMessages.enterResolverName'), t('digitalTwinMessages.resolveTitle'))
    if (!resolvedBy) return false
    await resolveAlertAPI(id, solution, resolvedBy)
    return true
  }, 'message.operationSuccess', t, wsConnected, loaders)
  return { createAlert, ackAlert, resolveAlert }
}

function createEmptyAlertRule(): AlertRuleForm {
  return {
    ruleCode: '', ruleName: '', description: '', deviceType: '', deviceCode: '',
    workshopId: '', metricType: 'TEMPERATURE', operator: 'GT', thresholdValue: 80,
    durationSeconds: 60, level: 'WARNING', alertType: 'PRODUCTION',
    titleTemplate: '', descriptionTemplate: '', enabled: true
  }
}

function useRuleActions(state: DigitalTwinState, loaders: ReturnType<typeof useDigitalTwinLoaders>, t: Translate) {
  const openRuleForm = (rule?: AlertRule) => {
    state.editRuleId.value = rule?.id
    state.ruleForm.value = rule ? { ...rule } : createEmptyAlertRule()
    state.ruleDialog.value = true
  }
  const saveRule = () => runDigitalTwinAction(
    () => state.editRuleId.value
      ? updateAlertRuleAPI(state.editRuleId.value, state.ruleForm.value)
      : createAlertRuleAPI(state.ruleForm.value),
    'digitalTwinMessages.ruleSaved',
    'digitalTwinMessages.saveRuleFailed',
    t,
    async () => {
      state.ruleDialog.value = false
      await loaders.loadRules()
    }
  )
  const toggleRule = (id: number, enable: boolean) => runDigitalTwinAction(
    () => enable ? enableAlertRuleAPI(id) : disableAlertRuleAPI(id),
    enable ? 'digitalTwinMessages.ruleEnabled' : 'digitalTwinMessages.ruleDisabled',
    'digitalTwinMessages.toggleRuleFailed',
    t,
    loaders.loadRules
  )
  const removeRule = async (id: number) => {
    try {
      await ElMessageBox.confirm(t('digitalTwinMessages.deleteRuleConfirm'), t('common.confirm'), { type: 'warning' })
      await deleteAlertRuleAPI(id)
      ElMessage.success(t('digitalTwinMessages.ruleDeleted'))
      await loaders.loadRules()
    } catch (error: unknown) {
      if (error !== 'cancel' && error !== 'close') reportDigitalTwinActionFailure(error, 'message.operationFailed', t)
    }
  }
  return { openRuleForm, saveRule, toggleRule, removeRule }
}

function useDigitalTwinActions(state: DigitalTwinState, wsConnected: Ref<boolean>, loaders: ReturnType<typeof useDigitalTwinLoaders>, t: Translate) {
  return {
    ...useDeviceActions(state, wsConnected, loaders, t),
    ...useWorkshopActions(state, wsConnected, loaders, t),
    ...useProductionLineActions(state, wsConnected, loaders, t),
    ...useAlertActions(state, wsConnected, loaders, t),
    ...useRuleActions(state, loaders, t)
  }
}

function statusTag(status?: string): 'success' | 'warning' | 'danger' | 'info' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info'> = {
    RUNNING: 'success', IDLE: 'info', MAINTENANCE: 'warning', ERROR: 'danger', OFFLINE: 'danger'
  }
  return map[status || ''] || 'info'
}

function levelTag(level?: string): 'success' | 'warning' | 'danger' | 'info' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info'> = {
    INFO: 'info', WARNING: 'warning', ERROR: 'danger', CRITICAL: 'danger'
  }
  return map[level || ''] || 'info'
}

export const useDigitalTwinManagement = () => {
  const { t } = useI18n()
  const state = useDigitalTwinState()
  const disposed = ref(false)
  const loaders = useDigitalTwinLoaders(disposed, state, t)
  const refreshAll = useDigitalTwinRefresh(disposed, state, loaders)
  const { connected: wsConnected } = useDigitalTwinEvents(state.devices, state.workshops, state.lines, state.alerts, state.stats)
  useDigitalTwinLifecycle(refreshAll, disposed)
  const actions = useDigitalTwinActions(state, wsConnected, loaders, t)
  return { t, ...state, ...loaders, ...actions, refreshAll, statusTag, levelTag, wsConnected }
}
