import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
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
  type Operator, type Attendance, type TimeRecord, type WorkCenterAssignment,
} from '@/apis/labor'

export const useMesLaborManagement = () => {
const { t } = useI18n()
const router = useRouter()
const activeTab = ref('operators')

const operatorLoading = ref(false)
const attendanceLoading = ref(false)
const timeRecordLoading = ref(false)
const assignmentLoading = ref(false)

const allOperators = ref<Operator[]>([])
const operatorList = computed(() => {
  const keyword = operatorQuery.value.operatorCode.trim().toLowerCase()
  return allOperators.value.filter(operator => !keyword || operator.operatorCode.toLowerCase().includes(keyword))
})
const attendanceList = ref<Attendance[]>([])
const timeRecordList = ref<TimeRecord[]>([])
const assignmentList = ref<WorkCenterAssignment[]>([])

const operatorQuery = ref<{ operatorCode: string; department: string; status: Operator['status'] | '' }>({ operatorCode: '', department: '', status: '' })
const timeRecordQuery = ref<{ operatorId: string; status: TimeRecord['status'] | '' }>({ operatorId: '', status: '' })
const showAssignDialog = ref(false)
const assignSubmitting = ref(false)
const assignForm = ref({ operatorId: 0, workCenterId: '', workCenterName: '', shiftType: 'DAY' as const })
let disposed = false
let operatorRequestId = 0
let attendanceRequestId = 0
let timeRecordRequestId = 0
let assignmentRequestId = 0

const operatorStatusOptions = [
  { value: 'ACTIVE', label: 'mes.labor.operatorStatusACTIVE' },
  { value: 'INACTIVE', label: 'mes.labor.operatorStatusINACTIVE' },
  { value: 'ON_LEAVE', label: 'mes.labor.operatorStatusON_LEAVE' },
  { value: 'TERMINATED', label: 'mes.labor.operatorStatusTERMINATED' },
]
const recordStatusOptions = [
  { value: 'DRAFT', label: 'mes.labor.recordStatusDRAFT' },
  { value: 'SUBMITTED', label: 'mes.labor.recordStatusSUBMITTED' },
  { value: 'APPROVED', label: 'mes.labor.recordStatusAPPROVED' },
  { value: 'REJECTED', label: 'mes.labor.recordStatusREJECTED' },
]

function getOpStatusType(s: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = { ACTIVE: 'success', INACTIVE: 'info', ON_LEAVE: 'warning', TERMINATED: 'danger' }
  return map[s] || 'info'
}
function getSkillLevelType(s: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = { TRAINEE: 'info', JUNIOR: 'primary', MIDDLE: 'warning', SENIOR: 'danger', MASTER: 'success' }
  return map[s] || 'info'
}
function getAttStatusType(s: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = { PRESENT: 'success', LATE: 'warning', ABSENT: 'danger', HALF_DAY: 'info', OVERTIME: 'primary', VACATION: 'info', SICK: 'warning', BUSINESS_TRIP: 'primary' }
  return map[s] || 'info'
}
function getRecStatusType(s: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = { DRAFT: 'info', SUBMITTED: 'primary', APPROVED: 'success', REJECTED: 'danger' }
  return map[s] || 'info'
}
function formatDT(dt: string) { return dt ? new Date(dt).toLocaleString() : '-' }

async function loadOperators() {
  if (disposed) return
  const requestId = ++operatorRequestId
  operatorLoading.value = true
  try {
    const params: { department?: string; status?: Operator['status'] } = {}
    if (operatorQuery.value.department) params.department = operatorQuery.value.department
    if (operatorQuery.value.status) params.status = operatorQuery.value.status
    const res = await getOperatorListAPI(params)
    if (!disposed && requestId === operatorRequestId) allOperators.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === operatorRequestId) {
      console.error('Failed to load operators:', error)
      ElMessage.error(t('mes.labor.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === operatorRequestId) operatorLoading.value = false
  }
}
async function loadAttendance() {
  if (disposed) return
  const requestId = ++attendanceRequestId
  attendanceLoading.value = true
  try {
    const res = await getAttendanceListAPI()
    if (!disposed && requestId === attendanceRequestId) attendanceList.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === attendanceRequestId) {
      console.error('Failed to load attendance:', error)
      ElMessage.error(t('mes.labor.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === attendanceRequestId) attendanceLoading.value = false
  }
}
const buildTimeRecordQuery = () => {
  const params: { operatorId?: number; status?: TimeRecord['status'] } = {}
  const operatorId = Number(timeRecordQuery.value.operatorId)
  if (Number.isSafeInteger(operatorId) && operatorId > 0) params.operatorId = operatorId
  if (timeRecordQuery.value.status) params.status = timeRecordQuery.value.status
  return params
}

async function loadTimeRecords() {
  if (disposed) return
  const requestId = ++timeRecordRequestId
  timeRecordLoading.value = true
  try {
    const res = await getTimeRecordListAPI(buildTimeRecordQuery())
    if (!disposed && requestId === timeRecordRequestId) timeRecordList.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === timeRecordRequestId) reportTimeRecordLoadFailure(error)
  } finally {
    if (!disposed && requestId === timeRecordRequestId) timeRecordLoading.value = false
  }
}

const reportTimeRecordLoadFailure = (error: unknown) => {
  console.error('Failed to load time records:', error)
  ElMessage.error(t('mes.labor.loadFailed'))
}
async function loadAssignments() {
  if (disposed) return
  const requestId = ++assignmentRequestId
  assignmentLoading.value = true
  try {
    const res = await getAssignmentListAPI()
    if (!disposed && requestId === assignmentRequestId) assignmentList.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === assignmentRequestId) {
      console.error('Failed to load work center assignments:', error)
      ElMessage.error(t('mes.labor.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === assignmentRequestId) assignmentLoading.value = false
  }
}

function getRequiredId(id?: number): number | null {
  if (!Number.isSafeInteger(id) || !id || id <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return null
  }
  return id
}

function handleFilter() { loadOperators() }
function handleCreate() { router.push({ name: 'laborForm' }) }
function handleView(row: Operator) { const id = getRequiredId(row.id); if (id) router.push({ name: 'laborDetail', query: { id } }) }
function handleEdit(row: Operator) { const id = getRequiredId(row.id); if (id) router.push({ name: 'laborForm', query: { id } }) }
async function handleDelete(row: Operator) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    await ElMessageBox.confirm(t('mes.labor.confirmDelete'), t('common.warning'),
      { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' })
    await deleteOperatorAPI(id)
    ElMessage.success(t('common.deleteSuccess'))
    loadOperators()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete operator:', error)
      ElMessage.error(t('mes.labor.deleteFailed'))
    }
  }
}

async function handleClockIn() {
  try {
    const { value: oid } = await ElMessageBox.prompt(t('mes.labor.operatorIdPrompt'), t('mes.labor.clockIn'),
      { inputPattern: /^[1-9]\d*$/, inputErrorMessage: t('mes.labor.operatorIdInvalid') })
    const operatorId = Number(oid)
    if (!Number.isSafeInteger(operatorId) || operatorId <= 0) return
    await clockInAPI(operatorId)
    ElMessage.success(t('mes.labor.clockInSuccess'))
    loadAttendance()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to clock in operator:', error)
      ElMessage.error(t('mes.labor.clockInFailed'))
    }
  }
}
async function handleClockOut() {
  try {
    const { value: oid } = await ElMessageBox.prompt(t('mes.labor.operatorIdPrompt'), t('mes.labor.clockOut'),
      { inputPattern: /^[1-9]\d*$/, inputErrorMessage: t('mes.labor.operatorIdInvalid') })
    const operatorId = Number(oid)
    if (!Number.isSafeInteger(operatorId) || operatorId <= 0) return
    await clockOutAPI(operatorId)
    ElMessage.success(t('mes.labor.clockOutSuccess'))
    loadAttendance()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to clock out operator:', error)
      ElMessage.error(t('mes.labor.clockOutFailed'))
    }
  }
}

async function handleEndRecord(row: TimeRecord) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    await endTimeRecordAPI(id)
    ElMessage.success(t('mes.labor.endSuccess'))
    loadTimeRecords()
  } catch (error: unknown) {
    console.error('Failed to end time record:', error)
    ElMessage.error(t('mes.labor.endRecordFailed'))
  }
}
async function handleSubmitRecord(row: TimeRecord) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    await submitTimeRecordAPI(id)
    ElMessage.success(t('mes.labor.submitSuccess'))
    loadTimeRecords()
  } catch (error: unknown) {
    console.error('Failed to submit time record:', error)
    ElMessage.error(t('mes.labor.submitRecordFailed'))
  }
}
async function handleApproveRecord(row: TimeRecord) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    const { value } = await ElMessageBox.prompt(t('mes.labor.approvedByPrompt'), t('mes.labor.approve'),
      { inputPattern: /.+/, inputErrorMessage: t('mes.labor.approvedByRequired') })
    await approveTimeRecordAPI(id, value)
    ElMessage.success(t('mes.labor.approveSuccess'))
    loadTimeRecords()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to approve time record:', error)
      ElMessage.error(t('mes.labor.approveFailed'))
    }
  }
}
async function handleRejectRecord(row: TimeRecord) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    const { value } = await ElMessageBox.prompt(t('mes.labor.approvedByPrompt'), t('mes.labor.reject'),
      { inputPattern: /.+/, inputErrorMessage: t('mes.labor.approvedByRequired') })
    await rejectTimeRecordAPI(id, value)
    ElMessage.success(t('mes.labor.rejectSuccess'))
    loadTimeRecords()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to reject time record:', error)
      ElMessage.error(t('mes.labor.rejectFailed'))
    }
  }
}
async function handleDeleteRecord(row: TimeRecord) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    await ElMessageBox.confirm(t('mes.labor.confirmDeleteRecord'), t('common.warning'),
      { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' })
    await deleteTimeRecordAPI(id)
    ElMessage.success(t('common.deleteSuccess'))
    loadTimeRecords()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete time record:', error)
      ElMessage.error(t('mes.labor.deleteRecordFailed'))
    }
  }
}

async function handleEndAssignment(row: WorkCenterAssignment) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    await ElMessageBox.confirm(t('mes.labor.confirmEndAssignment'), t('common.warning'),
      { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' })
    await endAssignmentAPI(id)
    ElMessage.success(t('mes.labor.endAssignmentSuccess'))
    loadAssignments()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to end work center assignment:', error)
      ElMessage.error(t('mes.labor.endAssignmentFailed'))
    }
  }
}

async function submitAssignment() {
  if (!Number.isSafeInteger(assignForm.value.operatorId) || assignForm.value.operatorId <= 0 || !assignForm.value.workCenterId.trim()) {
    ElMessage.warning(t('mes.labor.operatorIdInvalid'))
    return
  }
  assignSubmitting.value = true
  try {
    await createAssignmentAPI(assignForm.value)
    ElMessage.success(t('mes.labor.createAssignmentSuccess'))
    showAssignDialog.value = false
    loadAssignments()
  } catch (error: unknown) {
    console.error('Failed to create work center assignment:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    assignSubmitting.value = false
  }
}

onMounted(() => {
  loadOperators()
  loadAttendance()
  loadTimeRecords()
  loadAssignments()
})

onBeforeUnmount(() => {
  disposed = true
  operatorRequestId += 1
  attendanceRequestId += 1
  timeRecordRequestId += 1
  assignmentRequestId += 1
})

  return {
    t,
    activeTab,
    operatorLoading,
    attendanceLoading,
    timeRecordLoading,
    assignmentLoading,
    operatorList,
    attendanceList,
    timeRecordList,
    assignmentList,
    operatorQuery,
    timeRecordQuery,
    showAssignDialog,
    assignSubmitting,
    assignForm,
    operatorStatusOptions,
    recordStatusOptions,
    getOpStatusType,
    getSkillLevelType,
    getAttStatusType,
    getRecStatusType,
    formatDT,
    loadTimeRecords,
    handleFilter,
    handleCreate,
    handleView,
    handleEdit,
    handleDelete,
    handleClockIn,
    handleClockOut,
    handleEndRecord,
    handleSubmitRecord,
    handleApproveRecord,
    handleRejectRecord,
    handleDeleteRecord,
    handleEndAssignment,
    submitAssignment
  }

}
