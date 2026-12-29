import { ref, computed, onMounted, onBeforeUnmount, type Ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import {
  getOperatorListAPI, deleteOperatorAPI,
  clockInAPI, clockOutAPI, getAttendanceListAPI,
  endTimeRecordAPI, submitTimeRecordAPI,
  approveTimeRecordAPI, rejectTimeRecordAPI, getTimeRecordListAPI,
  deleteTimeRecordAPI,
  createAssignmentAPI, endAssignmentAPI, getAssignmentListAPI,
  type Operator, type Attendance, type TimeRecord, type WorkCenterAssignment
} from '@/apis/labor'

type DisposedRef = Ref<boolean>
type Translate = ReturnType<typeof useI18n>['t']

function useOperatorState() {
  const operatorLoading = ref(false)
  const allOperators = ref<Operator[]>([])
  const operatorQuery = ref<{ operatorCode: string; department: string; status: Operator['status'] | '' }>({
    operatorCode: '', department: '', status: ''
  })
  const operatorList = computed(() => {
    const keyword = operatorQuery.value.operatorCode.trim().toLowerCase()
    return allOperators.value.filter(operator => !keyword || operator.operatorCode.toLowerCase().includes(keyword))
  })
  const operatorStatusOptions = [
    { value: 'ACTIVE', label: 'mes.labor.operatorStatusACTIVE' },
    { value: 'INACTIVE', label: 'mes.labor.operatorStatusINACTIVE' },
    { value: 'ON_LEAVE', label: 'mes.labor.operatorStatusON_LEAVE' },
    { value: 'TERMINATED', label: 'mes.labor.operatorStatusTERMINATED' }
  ]
  return { operatorLoading, allOperators, operatorQuery, operatorList, operatorStatusOptions }
}

function useAttendanceState() {
  const attendanceLoading = ref(false)
  const attendanceList = ref<Attendance[]>([])
  return { attendanceLoading, attendanceList }
}

function useTimeRecordState() {
  const timeRecordLoading = ref(false)
  const timeRecordList = ref<TimeRecord[]>([])
  const timeRecordQuery = ref<{ operatorId: string; status: TimeRecord['status'] | '' }>({ operatorId: '', status: '' })
  const recordStatusOptions = [
    { value: 'DRAFT', label: 'mes.labor.recordStatusDRAFT' },
    { value: 'SUBMITTED', label: 'mes.labor.recordStatusSUBMITTED' },
    { value: 'APPROVED', label: 'mes.labor.recordStatusAPPROVED' },
    { value: 'REJECTED', label: 'mes.labor.recordStatusREJECTED' }
  ]
  return { timeRecordLoading, timeRecordList, timeRecordQuery, recordStatusOptions }
}

function useAssignmentState() {
  const assignmentLoading = ref(false)
  const assignmentList = ref<WorkCenterAssignment[]>([])
  const showAssignDialog = ref(false)
  const assignSubmitting = ref(false)
  const assignForm = ref({ operatorId: 0, workCenterId: '', workCenterName: '', shiftType: 'DAY' as const })
  return { assignmentLoading, assignmentList, showAssignDialog, assignSubmitting, assignForm }
}

function useMesLaborState() {
  const activeTab = ref('operators')
  return { activeTab, ...useOperatorState(), ...useAttendanceState(), ...useTimeRecordState(), ...useAssignmentState() }
}

type MesLaborState = ReturnType<typeof useMesLaborState>

function getOpStatusType(status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = {
    ACTIVE: 'success', INACTIVE: 'info', ON_LEAVE: 'warning', TERMINATED: 'danger'
  }
  return map[status] || 'info'
}

function getSkillLevelType(status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = {
    TRAINEE: 'info', JUNIOR: 'primary', MIDDLE: 'warning', SENIOR: 'danger', MASTER: 'success'
  }
  return map[status] || 'info'
}

function getAttStatusType(status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = {
    PRESENT: 'success', LATE: 'warning', ABSENT: 'danger', HALF_DAY: 'info',
    OVERTIME: 'primary', VACATION: 'info', SICK: 'warning', BUSINESS_TRIP: 'primary'
  }
  return map[status] || 'info'
}

function getRecStatusType(status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = {
    DRAFT: 'info', SUBMITTED: 'primary', APPROVED: 'success', REJECTED: 'danger'
  }
  return map[status] || 'info'
}

function formatDT(value: string) {
  return value ? new Date(value).toLocaleString() : '-'
}

function reportLaborFailure(error: unknown, operation: string, messageKey: string, t: Translate) {
  console.error(operation, error)
  ElMessage.error(t(messageKey))
}

function buildOperatorParams(state: MesLaborState) {
  const params: { department?: string; status?: Operator['status'] } = {}
  if (state.operatorQuery.value.department) params.department = state.operatorQuery.value.department
  if (state.operatorQuery.value.status) params.status = state.operatorQuery.value.status
  return params
}

function useOperatorLoader(disposed: DisposedRef, state: MesLaborState, t: Translate) {
  let requestId = 0
  const loadOperators = async () => {
    if (disposed.value) return
    const currentRequestId = ++requestId
    state.operatorLoading.value = true
    try {
      const response = await getOperatorListAPI(buildOperatorParams(state))
      if (!disposed.value && currentRequestId === requestId) state.allOperators.value = response.data || []
    } catch (error: unknown) {
      if (!disposed.value && currentRequestId === requestId) reportLaborFailure(error, 'Failed to load operators:', 'mes.labor.loadFailed', t)
    } finally {
      if (!disposed.value && currentRequestId === requestId) state.operatorLoading.value = false
    }
  }
  return loadOperators
}

function useAttendanceLoader(disposed: DisposedRef, state: MesLaborState, t: Translate) {
  let requestId = 0
  const loadAttendance = async () => {
    if (disposed.value) return
    const currentRequestId = ++requestId
    state.attendanceLoading.value = true
    try {
      const response = await getAttendanceListAPI()
      if (!disposed.value && currentRequestId === requestId) state.attendanceList.value = response.data || []
    } catch (error: unknown) {
      if (!disposed.value && currentRequestId === requestId) reportLaborFailure(error, 'Failed to load attendance:', 'mes.labor.loadFailed', t)
    } finally {
      if (!disposed.value && currentRequestId === requestId) state.attendanceLoading.value = false
    }
  }
  return loadAttendance
}

function buildTimeRecordQuery(state: MesLaborState) {
  const params: { operatorId?: number; status?: TimeRecord['status'] } = {}
  const operatorId = Number(state.timeRecordQuery.value.operatorId)
  if (Number.isSafeInteger(operatorId) && operatorId > 0) params.operatorId = operatorId
  if (state.timeRecordQuery.value.status) params.status = state.timeRecordQuery.value.status
  return params
}

function reportTimeRecordLoadFailure(error: unknown, t: Translate) {
  reportLaborFailure(error, 'Failed to load time records:', 'mes.labor.loadFailed', t)
}

function useTimeRecordLoader(disposed: DisposedRef, state: MesLaborState, t: Translate) {
  let requestId = 0
  const loadTimeRecords = async () => {
    if (disposed.value) return
    const currentRequestId = ++requestId
    state.timeRecordLoading.value = true
    try {
      const response = await getTimeRecordListAPI(buildTimeRecordQuery(state))
      if (!disposed.value && currentRequestId === requestId) state.timeRecordList.value = response.data || []
    } catch (error: unknown) {
      if (!disposed.value && currentRequestId === requestId) reportTimeRecordLoadFailure(error, t)
    } finally {
      if (!disposed.value && currentRequestId === requestId) state.timeRecordLoading.value = false
    }
  }
  return loadTimeRecords
}

function useAssignmentLoader(disposed: DisposedRef, state: MesLaborState, t: Translate) {
  let requestId = 0
  const loadAssignments = async () => {
    if (disposed.value) return
    const currentRequestId = ++requestId
    state.assignmentLoading.value = true
    try {
      const response = await getAssignmentListAPI()
      if (!disposed.value && currentRequestId === requestId) state.assignmentList.value = response.data || []
    } catch (error: unknown) {
      if (!disposed.value && currentRequestId === requestId) reportLaborFailure(error, 'Failed to load work center assignments:', 'mes.labor.loadFailed', t)
    } finally {
      if (!disposed.value && currentRequestId === requestId) state.assignmentLoading.value = false
    }
  }
  return loadAssignments
}

function useMesLaborLoaders(disposed: DisposedRef, state: MesLaborState, t: Translate) {
  return {
    loadOperators: useOperatorLoader(disposed, state, t),
    loadAttendance: useAttendanceLoader(disposed, state, t),
    loadTimeRecords: useTimeRecordLoader(disposed, state, t),
    loadAssignments: useAssignmentLoader(disposed, state, t)
  }
}

function getRequiredId(id: number | undefined, t: Translate): number | null {
  if (!Number.isSafeInteger(id) || !id || id <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return null
  }
  return id
}

function isDismissed(error: unknown) {
  return error === 'cancel' || error === 'close'
}

function useOperatorNavigationActions(router: ReturnType<typeof useRouter>, t: Translate) {
  const handleCreate = () => router.push({ name: 'laborForm' })
  const handleView = (row: Operator) => {
    const id = getRequiredId(row.id, t)
    if (id) router.push({ name: 'laborDetail', query: { id } })
  }
  const handleEdit = (row: Operator) => {
    const id = getRequiredId(row.id, t)
    if (id) router.push({ name: 'laborForm', query: { id } })
  }
  return { handleCreate, handleView, handleEdit }
}

function useOperatorDeleteAction(loadOperators: () => Promise<void>, t: Translate) {
  return async (row: Operator) => {
    const id = getRequiredId(row.id, t)
    if (!id) return
    try {
      await ElMessageBox.confirm(t('mes.labor.confirmDelete'), t('common.warning'), {
        confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning'
      })
      await deleteOperatorAPI(id)
      ElMessage.success(t('common.deleteSuccess'))
      await loadOperators()
    } catch (error: unknown) {
      if (!isDismissed(error)) reportLaborFailure(error, 'Failed to delete operator:', 'mes.labor.deleteFailed', t)
    }
  }
}

function useOperatorActions(router: ReturnType<typeof useRouter>, loadOperators: () => Promise<void>, t: Translate) {
  return {
    handleFilter: () => { void loadOperators() },
    ...useOperatorNavigationActions(router, t),
    handleDelete: useOperatorDeleteAction(loadOperators, t)
  }
}

async function promptOperatorId(titleKey: string, t: Translate) {
  const result = await ElMessageBox.prompt(t('mes.labor.operatorIdPrompt'), t(titleKey), {
    inputPattern: /^[1-9]\d*$/,
    inputErrorMessage: t('mes.labor.operatorIdInvalid')
  })
  const id = Number(result.value)
  return Number.isSafeInteger(id) && id > 0 ? id : null
}

async function runClockAction(
  titleKey: string,
  successKey: string,
  failureKey: string,
  action: (id: number) => Promise<unknown>,
  loadAttendance: () => Promise<void>,
  t: Translate
) {
  try {
    const id = await promptOperatorId(titleKey, t)
    if (id === null) return
    await action(id)
    ElMessage.success(t(successKey))
    await loadAttendance()
  } catch (error: unknown) {
    if (!isDismissed(error)) reportLaborFailure(error, 'Failed to update attendance:', failureKey, t)
  }
}

function useAttendanceActions(loadAttendance: () => Promise<void>, t: Translate) {
  const handleClockIn = () => runClockAction('mes.labor.clockIn', 'mes.labor.clockInSuccess', 'mes.labor.clockInFailed', clockInAPI, loadAttendance, t)
  const handleClockOut = () => runClockAction('mes.labor.clockOut', 'mes.labor.clockOutSuccess', 'mes.labor.clockOutFailed', clockOutAPI, loadAttendance, t)
  return { handleClockIn, handleClockOut }
}

interface TimeRecordActionOptions {
  successKey: string
  failureKey: string
  confirmKey?: string
  promptTitleKey?: string
}

async function getTimeRecordActionValue(options: TimeRecordActionOptions, t: Translate) {
  if (options.confirmKey) {
    await ElMessageBox.confirm(t(options.confirmKey), t('common.warning'), {
      confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning'
    })
  }
  if (!options.promptTitleKey) return undefined
  const result = await ElMessageBox.prompt(t('mes.labor.approvedByPrompt'), t(options.promptTitleKey), {
    inputPattern: /.+/, inputErrorMessage: t('mes.labor.approvedByRequired')
  })
  return result.value
}

async function runTimeRecordAction(
  row: TimeRecord,
  action: (id: number, value?: string) => Promise<unknown>,
  options: TimeRecordActionOptions,
  loadTimeRecords: () => Promise<void>,
  t: Translate
) {
  const id = getRequiredId(row.id, t)
  if (!id) return
  try {
    const value = await getTimeRecordActionValue(options, t)
    await action(id, value)
    ElMessage.success(t(options.successKey))
    await loadTimeRecords()
  } catch (error: unknown) {
    if (!isDismissed(error)) reportLaborFailure(error, 'Failed to update time record:', options.failureKey, t)
  }
}

function useTimeRecordActions(loadTimeRecords: () => Promise<void>, t: Translate) {
  const handleEndRecord = (row: TimeRecord) => runTimeRecordAction(row, id => endTimeRecordAPI(id), {
    successKey: 'mes.labor.endSuccess', failureKey: 'mes.labor.endRecordFailed'
  }, loadTimeRecords, t)
  const handleSubmitRecord = (row: TimeRecord) => runTimeRecordAction(row, id => submitTimeRecordAPI(id), {
    successKey: 'mes.labor.submitSuccess', failureKey: 'mes.labor.submitRecordFailed'
  }, loadTimeRecords, t)
  const handleApproveRecord = (row: TimeRecord) => runTimeRecordAction(row, (id, value) => approveTimeRecordAPI(id, value ?? ''), {
    successKey: 'mes.labor.approveSuccess', failureKey: 'mes.labor.approveFailed', promptTitleKey: 'mes.labor.approve'
  }, loadTimeRecords, t)
  const handleRejectRecord = (row: TimeRecord) => runTimeRecordAction(row, (id, value) => rejectTimeRecordAPI(id, value ?? ''), {
    successKey: 'mes.labor.rejectSuccess', failureKey: 'mes.labor.rejectFailed', promptTitleKey: 'mes.labor.reject'
  }, loadTimeRecords, t)
  const handleDeleteRecord = (row: TimeRecord) => runTimeRecordAction(row, id => deleteTimeRecordAPI(id), {
    successKey: 'common.deleteSuccess', failureKey: 'mes.labor.deleteRecordFailed', confirmKey: 'mes.labor.confirmDeleteRecord'
  }, loadTimeRecords, t)
  return { handleEndRecord, handleSubmitRecord, handleApproveRecord, handleRejectRecord, handleDeleteRecord }
}

function useAssignmentActions(state: MesLaborState, loadAssignments: () => Promise<void>, t: Translate) {
  const handleEndAssignment = (row: WorkCenterAssignment) => runAssignmentEnd(row, loadAssignments, t)
  const submitAssignment = () => runAssignmentCreate(state, loadAssignments, t)
  return { handleEndAssignment, submitAssignment }
}

async function runAssignmentEnd(row: WorkCenterAssignment, loadAssignments: () => Promise<void>, t: Translate) {
  const id = getRequiredId(row.id, t)
  if (!id) return
  try {
    await ElMessageBox.confirm(t('mes.labor.confirmEndAssignment'), t('common.warning'), {
      confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning'
    })
    await endAssignmentAPI(id)
    ElMessage.success(t('mes.labor.endAssignmentSuccess'))
    await loadAssignments()
  } catch (error: unknown) {
    if (!isDismissed(error)) reportLaborFailure(error, 'Failed to end work center assignment:', 'mes.labor.endAssignmentFailed', t)
  }
}

async function runAssignmentCreate(state: MesLaborState, loadAssignments: () => Promise<void>, t: Translate) {
  if (!Number.isSafeInteger(state.assignForm.value.operatorId) || state.assignForm.value.operatorId <= 0 || !state.assignForm.value.workCenterId.trim()) {
    ElMessage.warning(t('mes.labor.operatorIdInvalid'))
    return
  }
  state.assignSubmitting.value = true
  try {
    await createAssignmentAPI(state.assignForm.value)
    ElMessage.success(t('mes.labor.createAssignmentSuccess'))
    state.showAssignDialog.value = false
    await loadAssignments()
  } catch (error: unknown) {
    reportLaborFailure(error, 'Failed to create work center assignment:', 'message.operationFailed', t)
  } finally {
    state.assignSubmitting.value = false
  }
}

function useMesLaborLifecycle(loaders: ReturnType<typeof useMesLaborLoaders>, disposed: DisposedRef) {
  useMesLaborLifecycle(loaders, disposed)
}

function useMesLaborLifecycle(loaders: ReturnType<typeof useMesLaborLoaders>, disposed: DisposedRef) {
  onMounted(() => {
    void loaders.loadOperators()
    void loaders.loadAttendance()
    void loaders.loadTimeRecords()
    void loaders.loadAssignments()
  })
  onBeforeUnmount(() => { disposed.value = true })
}

function useMesLaborActionControllers(
  router: ReturnType<typeof useRouter>,
  state: MesLaborState,
  loaders: ReturnType<typeof useMesLaborLoaders>,
  t: Translate
) {
  return {
    ...useOperatorActions(router, loaders.loadOperators, t),
    ...useAttendanceActions(loaders.loadAttendance, t),
    ...useTimeRecordActions(loaders.loadTimeRecords, t),
    ...useAssignmentActions(state, loaders.loadAssignments, t)
  }
}

export const useMesLaborManagement = () => {
  const { t } = useI18n()
  const router = useRouter()
  const state = useMesLaborState()
  const disposed = ref(false)
  const loaders = useMesLaborLoaders(disposed, state, t)
  useMesLaborLifecycle(loaders, disposed)
  const actions = useMesLaborActionControllers(router, state, loaders, t)
  return {
    t, ...state, ...loaders, ...actions,
    getOpStatusType, getSkillLevelType, getAttStatusType, getRecStatusType, formatDT
  }
}
