import { ref, onMounted, reactive, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { createCashPlanAPI, updateCashPlanAPI, listCashPlansAPI, deleteCashPlanAPI, submitCashPlanAPI, approveCashPlanAPI, rejectCashPlanAPI } from '@/apis/cash'
import type { CashPlan } from '@/apis/cash'
import { getLocale, t } from '@/locales'

type CashPlanType = 'ANNUAL' | 'QUARTERLY' | 'MONTHLY' | 'WEEKLY'

interface CashPlanLine {
  categoryCode: string
  categoryName: string
  flowDirection: 'INFLOW' | 'OUTFLOW'
  plannedAmount: number
  plannedDate: string
  remark: string
}

interface CashPlanForm {
  planCode: string
  planName: string
  type: CashPlanType
  period: string
  startDate: string
  endDate: string
  departmentId: number | undefined
  departmentName: string
  remark: string
  lines: CashPlanLine[]
}

function createCashPlanForm(currentYear: number): CashPlanForm {
  return {
    planCode: '', planName: '', type: 'ANNUAL', period: `FY${currentYear}`,
    startDate: '', endDate: '', departmentId: undefined, departmentName: '',
    remark: '', lines: []
  }
}

function getIsoWeekCount(year: number) {
  const date = new Date(Date.UTC(year, 11, 28))
  const day = (date.getUTCDay() + 6) % 7
  const thursday = new Date(date)
  thursday.setUTCDate(date.getUTCDate() - day + 3)
  const januaryFourth = new Date(Date.UTC(year, 0, 4))
  const firstDay = (januaryFourth.getUTCDay() + 6) % 7
  januaryFourth.setUTCDate(januaryFourth.getUTCDate() - firstDay + 3)
  return 1 + Math.round((thursday.getTime() - januaryFourth.getTime()) / 604800000)
}

function getCashPlanPeriodOptions(currentYear: number, type: CashPlanType) {
  const years = Array.from({ length: 5 }, (_, index) => currentYear - 1 + index)
  if (type === 'ANNUAL') return years.map(year => `FY${year}`)
  if (type === 'QUARTERLY') return years.flatMap(year => [1, 2, 3, 4].map(quarter => `Q${quarter}_${year}`))
  if (type === 'MONTHLY') return years.flatMap(year => Array.from({ length: 12 }, (_, index) => `M${year}_${String(index + 1).padStart(2, '0')}`))
  return years.flatMap(year => Array.from({ length: getIsoWeekCount(year) }, (_, index) => `W${year}_${String(index + 1).padStart(2, '0')}`))
}

function useCashPlanOptions(currentYear: number, planForm: CashPlanForm) {
  return {
    statusOptions: computed(() => [
      { label: t('cash.plan.draft'), value: 'DRAFT' },
      { label: t('cash.plan.pending'), value: 'PENDING_APPROVAL' },
      { label: t('cash.plan.approved'), value: 'APPROVED' },
      { label: t('cash.plan.rejected'), value: 'REJECTED' },
      { label: t('cash.plan.closed'), value: 'CLOSED' }
    ]),
    typeOptions: computed(() => [
      { label: t('cash.plan.annual'), value: 'ANNUAL' },
      { label: t('cash.plan.quarterly'), value: 'QUARTERLY' },
      { label: t('cash.plan.monthly'), value: 'MONTHLY' },
      { label: t('cash.plan.weekly'), value: 'WEEKLY' }
    ]),
    periodOptions: computed(() => getCashPlanPeriodOptions(currentYear, planForm.type))
  }
}

function useCashPlanState() {
  const currentYear = new Date().getFullYear()
  const planForm = reactive(createCashPlanForm(currentYear))
  return {
    listQuery: reactive({ status: '' }),
    list: ref<CashPlan[]>([]),
    listLoading: ref(true),
    dialogVisible: ref(false),
    detailVisible: ref(false),
    saveLoading: ref(false),
    editingId: ref<number | null>(null),
    currentYear,
    selectedPlan: ref<CashPlan | null>(null),
    planForm,
    ...useCashPlanOptions(currentYear, planForm)
  }
}

type CashPlanState = ReturnType<typeof useCashPlanState>

function getAnnualPeriodRange(match: RegExpExecArray) {
  const year = Number(match[1])
  return { start: new Date(year, 0, 1), end: new Date(year, 11, 31) }
}

function getQuarterPeriodRange(match: RegExpExecArray) {
  const year = Number(match[2])
  const month = (Number(match[1]) - 1) * 3
  return { start: new Date(year, month, 1), end: new Date(year, month + 3, 0) }
}

function getMonthPeriodRange(match: RegExpExecArray) {
  const year = Number(match[1])
  const month = Number(match[2])
  return { start: new Date(year, month - 1, 1), end: new Date(year, month, 0) }
}

function getWeekPeriodRange(match: RegExpExecArray) {
  const year = Number(match[1])
  const week = Number(match[2])
  const start = new Date(year, 0, 4)
  start.setDate(start.getDate() - ((start.getDay() + 6) % 7) + (week - 1) * 7)
  const end = new Date(start)
  end.setDate(start.getDate() + 6)
  return { start, end }
}

function getCashPlanPeriodRange(period: string) {
  const annual = /^FY(\d{4})$/.exec(period)
  const quarterly = /^Q([1-4])_(\d{4})$/.exec(period)
  const monthly = /^M(\d{4})_(0[1-9]|1[0-2])$/.exec(period)
  const weekly = /^W(\d{4})_(0[1-9]|[1-4][0-9]|5[0-3])$/.exec(period)
  if (annual) return getAnnualPeriodRange(annual)
  if (quarterly) return getQuarterPeriodRange(quarterly)
  if (monthly) return getMonthPeriodRange(monthly)
  return weekly ? getWeekPeriodRange(weekly) : null
}

function formatCashPlanDate(date: Date) {
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`
}

function updateCashPlanPeriod(state: CashPlanState) {
  const range = getCashPlanPeriodRange(state.planForm.period)
  if (!range) return
  state.planForm.startDate = formatCashPlanDate(range.start)
  state.planForm.endDate = formatCashPlanDate(range.end)
}

function createCashPlanListActions(state: CashPlanState) {
  const getList = async () => {
    state.listLoading.value = true
    try {
      const response = await listCashPlansAPI({ status: state.listQuery.status })
      state.list.value = response.data || []
    } catch (error: unknown) {
      console.error('Failed to load cash plan list:', error)
      ElMessage.error(t('cash.plan.loadFailed'))
    } finally {
      state.listLoading.value = false
    }
  }
  const handleSearch = () => void getList()
  const handleReset = () => {
    state.listQuery.status = ''
    void getList()
  }
  return { getList, handleSearch, handleReset }
}

function resetCashPlanForm(state: CashPlanState) {
  Object.assign(state.planForm, createCashPlanForm(state.currentYear))
  updateCashPlanPeriod(state)
}

function buildCashPlanEditForm(row: CashPlan) {
  return {
    planCode: row.planCode, planName: row.planName, type: row.type, period: row.period,
    startDate: row.startDate, endDate: row.endDate, departmentId: row.departmentId,
    departmentName: row.departmentName, remark: row.remark || '',
    lines: (row.lines || []).map(line => ({
      categoryCode: line.categoryCode, categoryName: line.categoryName, flowDirection: line.flowDirection,
      plannedAmount: line.plannedAmount, plannedDate: line.plannedDate, remark: line.remark || ''
    }))
  }
}

function validateCashPlanForm(state: CashPlanState) {
  const form = state.planForm
  if (!form.planCode.trim() || !form.planName.trim() || !form.type || !form.period || !form.startDate || !form.endDate || form.startDate > form.endDate) {
    ElMessage.warning(t('cash.plan.requiredFields'))
    return false
  }
  if (form.lines.length === 0) {
    ElMessage.warning(t('cash.plan.linesRequired'))
    return false
  }
  const invalidLine = form.lines.some(line => !line.categoryCode.trim() || !line.categoryName.trim() || !line.plannedDate || line.plannedAmount < 0 || line.plannedDate < form.startDate || line.plannedDate > form.endDate)
  if (invalidLine) {
    ElMessage.warning(t('cash.plan.invalidLine'))
    return false
  }
  return true
}

function buildCashPlanCreatePayload(state: CashPlanState) {
  const form = state.planForm
  return {
    planCode: form.planCode, planName: form.planName, type: form.type, period: form.period,
    startDate: form.startDate, endDate: form.endDate, departmentId: form.departmentId,
    departmentName: form.departmentName, remark: form.remark, lines: form.lines
  }
}

async function saveCashPlan(state: CashPlanState, currentEditingId: number | null) {
  const form = state.planForm
  if (currentEditingId === null) {
    await createCashPlanAPI(buildCashPlanCreatePayload(state))
    ElMessage.success(t('cash.plan.createSuccess'))
    return
  }
  await updateCashPlanAPI(currentEditingId, {
    planName: form.planName, startDate: form.startDate, endDate: form.endDate,
    remark: form.remark, lines: form.lines
  })
  ElMessage.success(t('cash.plan.updateSuccess'))
}

async function handleCreateCashPlan(state: CashPlanState, getList: () => Promise<void>) {
  if (!validateCashPlanForm(state)) return
  const currentEditingId = state.editingId.value
  state.saveLoading.value = true
  try {
    await saveCashPlan(state, currentEditingId)
    state.dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    console.error('Failed to save cash plan:', error)
    ElMessage.error(currentEditingId === null ? t('cash.plan.createFailed') : t('cash.plan.updateFailed'))
  } finally {
    state.saveLoading.value = false
  }
}

function createCashPlanPeriodActions(state: CashPlanState) {
  const handlePeriodChange = () => updateCashPlanPeriod(state)
  const handlePlanTypeChange = () => {
    state.planForm.period = state.periodOptions.value.find(period => period.includes(String(state.currentYear))) || state.periodOptions.value[0] || ''
    handlePeriodChange()
  }
  return { handlePeriodChange, handlePlanTypeChange }
}

function createCashPlanDialogOpenActions(state: CashPlanState) {
  const handleAdd = () => {
    state.editingId.value = null
    resetCashPlanForm(state)
    state.dialogVisible.value = true
  }
  const handleAddLine = () => state.planForm.lines.push({
    categoryCode: '', categoryName: '', flowDirection: 'INFLOW', plannedAmount: 0, plannedDate: '', remark: ''
  })
  return { handleAdd, handleAddLine }
}

function createCashPlanRecordActions(state: CashPlanState, getList: () => Promise<void>) {
  const handleCreate = () => handleCreateCashPlan(state, getList)
  const handleEdit = (row: CashPlan) => {
    if (row.status !== 'DRAFT') return
    state.editingId.value = row.id
    Object.assign(state.planForm, buildCashPlanEditForm(row))
    state.dialogVisible.value = true
  }
  const handleView = (row: CashPlan) => {
    state.selectedPlan.value = row
    state.detailVisible.value = true
  }
  return { handleCreate, handleEdit, handleView }
}

function createCashPlanDialogActions(state: CashPlanState, getList: () => Promise<void>) {
  return { ...createCashPlanDialogOpenActions(state), ...createCashPlanRecordActions(state, getList) }
}

function createCashPlanFormActions(state: CashPlanState, getList: () => Promise<void>) {
  return { ...createCashPlanPeriodActions(state), ...createCashPlanDialogActions(state, getList) }
}

async function runCashPlanAction(
  row: CashPlan,
  action: (id: number) => Promise<unknown>,
  successKey: string,
  failureKey: string,
  getList: () => Promise<void>,
  confirmKey?: string
) {
  try {
    if (confirmKey) await ElMessageBox.confirm(t(confirmKey), t('common.warning'), { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' })
    await action(row.id)
    ElMessage.success(t(successKey))
    await getList()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to process cash plan:', error)
    ElMessage.error(t(failureKey))
  }
}

function createCashPlanWorkflowActions(getList: () => Promise<void>) {
  return {
    handleDelete: (row: CashPlan) => runCashPlanAction(row, deleteCashPlanAPI, 'cash.plan.deleteSuccess', 'cash.plan.deleteFailed', getList, 'cash.plan.confirmDelete'),
    handleSubmit: (row: CashPlan) => runCashPlanAction(row, submitCashPlanAPI, 'cash.plan.submitSuccess', 'cash.plan.submitFailed', getList),
    handleApprove: (row: CashPlan) => runCashPlanAction(row, approveCashPlanAPI, 'cash.plan.approveSuccess', 'cash.plan.approveFailed', getList),
    handleReject: (row: CashPlan) => runCashPlanAction(row, rejectCashPlanAPI, 'cash.plan.rejectSuccess', 'cash.plan.rejectFailed', getList)
  }
}

function useCashPlanDisplay() {
  const formatMoney = (value: number | undefined | null) => value == null ? '0.00' : new Intl.NumberFormat(getLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
  const typeLabels: Record<string, string> = {
    ANNUAL: t('cash.plan.annual'), QUARTERLY: t('cash.plan.quarterly'),
    MONTHLY: t('cash.plan.monthly'), WEEKLY: t('cash.plan.weekly')
  }
  const statusLabels: Record<string, string> = {
    DRAFT: t('cash.plan.draft'), PENDING_APPROVAL: t('cash.plan.pending'),
    APPROVED: t('cash.plan.approved'), REJECTED: t('cash.plan.rejected'), CLOSED: t('cash.plan.closed')
  }
  const statusTypes: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    DRAFT: 'info', PENDING_APPROVAL: 'warning', APPROVED: 'success', REJECTED: 'danger'
  }
  const getTypeLabel = (type: string) => typeLabels[type] || type
  const getFlowDirectionLabel = (direction: string) => direction === 'INFLOW' ? t('cash.plan.inflow') : t('cash.plan.outflow')
  const getStatusLabel = (status: string) => statusLabels[status] || status
  const getStatusType = (status: string) => statusTypes[status] || 'info'
  return { formatMoney, getTypeLabel, getFlowDirectionLabel, getStatusLabel, getStatusType }
}

export const useCashPlanManagement = () => {
  const state = useCashPlanState()
  const listActions = createCashPlanListActions(state)
  const formActions = createCashPlanFormActions(state, listActions.getList)
  const workflowActions = createCashPlanWorkflowActions(listActions.getList)
  const display = useCashPlanDisplay()
  onMounted(() => { void listActions.getList() })
  return { ...state, ...listActions, ...formActions, ...workflowActions, ...display }
}
