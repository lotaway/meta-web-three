import { ref, onMounted, reactive, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { createCashPlanAPI, updateCashPlanAPI, listCashPlansAPI, deleteCashPlanAPI, submitCashPlanAPI, approveCashPlanAPI, rejectCashPlanAPI } from '@/apis/cash'
import type { CashPlan } from '@/apis/cash'
import { getLocale, t } from '@/locales'

export const useCashPlanManagement = () => {
const listQuery = reactive({ status: '' })
const list = ref<CashPlan[]>([])
const listLoading = ref(true)
const dialogVisible = ref(false)
const detailVisible = ref(false)
const saveLoading = ref(false)
const editingId = ref<number | null>(null)
const currentYear = new Date().getFullYear()
const selectedPlan = ref<CashPlan | null>(null)
const planForm = reactive({
  planCode: '',
  planName: '',
  type: 'ANNUAL' as 'ANNUAL' | 'QUARTERLY' | 'MONTHLY' | 'WEEKLY',
  period: `FY${currentYear}`,
  startDate: '',
  endDate: '',
  departmentId: undefined as number | undefined,
  departmentName: '',
  remark: '',
  lines: [] as Array<{
    categoryCode: string
    categoryName: string
    flowDirection: 'INFLOW' | 'OUTFLOW'
    plannedAmount: number
    plannedDate: string
    remark: string
  }>
})

const statusOptions = computed(() => [
  { label: t('cash.plan.draft'), value: 'DRAFT' },
  { label: t('cash.plan.pending'), value: 'PENDING_APPROVAL' },
  { label: t('cash.plan.approved'), value: 'APPROVED' },
  { label: t('cash.plan.rejected'), value: 'REJECTED' },
  { label: t('cash.plan.closed'), value: 'CLOSED' }
])

const typeOptions = computed(() => [
  { label: t('cash.plan.annual'), value: 'ANNUAL' },
  { label: t('cash.plan.quarterly'), value: 'QUARTERLY' },
  { label: t('cash.plan.monthly'), value: 'MONTHLY' },
  { label: t('cash.plan.weekly'), value: 'WEEKLY' }
])

const periodOptions = computed(() => {
  const years = Array.from({ length: 5 }, (_, index) => currentYear - 1 + index)
  if (planForm.type === 'ANNUAL') return years.map(year => `FY${year}`)
  if (planForm.type === 'QUARTERLY') return years.flatMap(year => [1, 2, 3, 4].map(quarter => `Q${quarter}_${year}`))
  if (planForm.type === 'MONTHLY') return years.flatMap(year => Array.from({ length: 12 }, (_, index) => `M${year}_${String(index + 1).padStart(2, '0')}`))
  return years.flatMap(year => {
    const date = new Date(Date.UTC(year, 11, 28))
    const day = (date.getUTCDay() + 6) % 7
    const thursday = new Date(date)
    thursday.setUTCDate(date.getUTCDate() - day + 3)
    const januaryFourth = new Date(Date.UTC(year, 0, 4))
    const firstDay = (januaryFourth.getUTCDay() + 6) % 7
    januaryFourth.setUTCDate(januaryFourth.getUTCDate() - firstDay + 3)
    const weekCount = 1 + Math.round((thursday.getTime() - januaryFourth.getTime()) / 604800000)
    return Array.from({ length: weekCount }, (_, index) => `W${year}_${String(index + 1).padStart(2, '0')}`)
  })
})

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

const handlePeriodChange = () => {
  const range = getCashPlanPeriodRange(planForm.period)
  if (!range) return
  planForm.startDate = formatCashPlanDate(range.start)
  planForm.endDate = formatCashPlanDate(range.end)
}

const handlePlanTypeChange = () => {
  planForm.period = periodOptions.value.find(period => period.includes(String(currentYear))) || periodOptions.value[0] || ''
  handlePeriodChange()
}

const getList = async () => {
  listLoading.value = true
  try {
    const response = await listCashPlansAPI({ status: listQuery.status })
    list.value = response.data || []
  } catch (error) {
    console.error('Failed to load cash plan list:', error)
    ElMessage.error(t('cash.plan.loadFailed'))
  } finally {
    listLoading.value = false
  }
}

const handleSearch = () => {
  getList()
}

const handleReset = () => {
  listQuery.status = ''
  getList()
}

const handleAdd = () => {
  editingId.value = null
  Object.assign(planForm, {
    planCode: '',
    planName: '',
    type: 'ANNUAL',
    period: `FY${currentYear}`,
    startDate: '',
    endDate: '',
    departmentId: undefined,
    departmentName: '',
    remark: '',
    lines: []
  })
  handlePeriodChange()
  dialogVisible.value = true
}

const handleAddLine = () => {
  planForm.lines.push({
    categoryCode: '',
    categoryName: '',
    flowDirection: 'INFLOW',
    plannedAmount: 0,
    plannedDate: '',
    remark: ''
  })
}

const validateCashPlanForm = () => {
  if (!planForm.planCode.trim() || !planForm.planName.trim() || !planForm.type || !planForm.period || !planForm.startDate || !planForm.endDate || planForm.startDate > planForm.endDate) {
    ElMessage.warning(t('cash.plan.requiredFields'))
    return false
  }
  if (planForm.lines.length === 0) {
    ElMessage.warning(t('cash.plan.linesRequired'))
    return false
  }
  const invalidLine = planForm.lines.some(line => !line.categoryCode.trim() || !line.categoryName.trim() || !line.plannedDate || line.plannedAmount < 0 || line.plannedDate < planForm.startDate || line.plannedDate > planForm.endDate)
  if (invalidLine) {
    ElMessage.warning(t('cash.plan.invalidLine'))
    return false
  }
  return true
}

const buildCashPlanCreatePayload = () => ({
  planCode: planForm.planCode,
  planName: planForm.planName,
  type: planForm.type,
  period: planForm.period,
  startDate: planForm.startDate,
  endDate: planForm.endDate,
  departmentId: planForm.departmentId,
  departmentName: planForm.departmentName,
  remark: planForm.remark,
  lines: planForm.lines
})

const saveCashPlan = async (currentEditingId: number | null) => {
  if (currentEditingId === null) {
    await createCashPlanAPI(buildCashPlanCreatePayload())
    ElMessage.success(t('cash.plan.createSuccess'))
    return
  }
  await updateCashPlanAPI(currentEditingId, {
    planName: planForm.planName, startDate: planForm.startDate, endDate: planForm.endDate,
    remark: planForm.remark, lines: planForm.lines
  })
  ElMessage.success(t('cash.plan.updateSuccess'))
}

const handleCreate = async () => {
  if (!validateCashPlanForm()) return
  const currentEditingId = editingId.value
  saveLoading.value = true
  try {
    await saveCashPlan(currentEditingId)
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    console.error('Failed to save cash plan:', error)
    ElMessage.error(currentEditingId === null ? t('cash.plan.createFailed') : t('cash.plan.updateFailed'))
  } finally {
    saveLoading.value = false
  }
}

const buildCashPlanEditForm = (row: CashPlan) => ({
  planCode: row.planCode,
  planName: row.planName,
  type: row.type,
  period: row.period,
  startDate: row.startDate,
  endDate: row.endDate,
  departmentId: row.departmentId,
  departmentName: row.departmentName,
  remark: row.remark || '',
  lines: (row.lines || []).map(line => ({
    categoryCode: line.categoryCode, categoryName: line.categoryName, flowDirection: line.flowDirection,
    plannedAmount: line.plannedAmount, plannedDate: line.plannedDate, remark: line.remark || ''
  }))
})

const handleEdit = (row: CashPlan) => {
  if (row.status !== 'DRAFT') return
  editingId.value = row.id
  Object.assign(planForm, buildCashPlanEditForm(row))
  dialogVisible.value = true
}

const handleView = (row: CashPlan) => {
  selectedPlan.value = row
  detailVisible.value = true
}

const handleDelete = async (row: CashPlan) => {
  try {
    await ElMessageBox.confirm(t('cash.plan.confirmDelete'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await deleteCashPlanAPI(row.id)
    ElMessage.success(t('cash.plan.deleteSuccess'))
    getList()
  } catch (error) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete cash plan:', error)
      ElMessage.error(t('cash.plan.deleteFailed'))
    }
  }
}

const handleSubmit = async (row: CashPlan) => {
  try {
    await submitCashPlanAPI(row.id)
    ElMessage.success(t('cash.plan.submitSuccess'))
    getList()
  } catch (error) {
    console.error('Failed to submit cash plan:', error)
    ElMessage.error(t('cash.plan.submitFailed'))
  }
}

const handleApprove = async (row: CashPlan) => {
  try {
    await approveCashPlanAPI(row.id)
    ElMessage.success(t('cash.plan.approveSuccess'))
    getList()
  } catch (error) {
    console.error('Failed to approve cash plan:', error)
    ElMessage.error(t('cash.plan.approveFailed'))
  }
}

const handleReject = async (row: CashPlan) => {
  try {
    await rejectCashPlanAPI(row.id)
    ElMessage.success(t('cash.plan.rejectSuccess'))
    getList()
  } catch (error) {
    console.error('Failed to reject cash plan:', error)
    ElMessage.error(t('cash.plan.rejectFailed'))
  }
}

const formatMoney = (value: number | undefined | null) => {
  if (value === undefined || value === null) return '0.00'
  return new Intl.NumberFormat(getLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
}

const getTypeLabel = (type: string) => {
  const typeMap: Record<string, string> = {
    ANNUAL: t('cash.plan.annual'),
    QUARTERLY: t('cash.plan.quarterly'),
    MONTHLY: t('cash.plan.monthly'),
    WEEKLY: t('cash.plan.weekly')
  }
  return typeMap[type] || type
}

const getFlowDirectionLabel = (direction: string) => {
  return direction === 'INFLOW' ? t('cash.plan.inflow') : t('cash.plan.outflow')
}

const getStatusLabel = (status: string) => {
  const statusMap: Record<string, string> = {
    DRAFT: t('cash.plan.draft'),
    PENDING_APPROVAL: t('cash.plan.pending'),
    APPROVED: t('cash.plan.approved'),
    REJECTED: t('cash.plan.rejected'),
    CLOSED: t('cash.plan.closed')
  }
  return statusMap[status] || status
}

const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
  const typeMap: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    DRAFT: 'info',
    PENDING_APPROVAL: 'warning',
    APPROVED: 'success',
    REJECTED: 'danger'
  }
  return typeMap[status] || 'info'
}

onMounted(() => {
  getList()
})

  return {
    listQuery,
    list,
    listLoading,
    dialogVisible,
    detailVisible,
    saveLoading,
    editingId,
    currentYear,
    selectedPlan,
    planForm,
    statusOptions,
    typeOptions,
    periodOptions,
    handlePeriodChange,
    handlePlanTypeChange,
    getList,
    handleSearch,
    handleReset,
    handleAdd,
    handleAddLine,
    handleCreate,
    handleEdit,
    handleView,
    handleDelete,
    handleSubmit,
    handleApprove,
    handleReject,
    formatMoney,
    getTypeLabel,
    getFlowDirectionLabel,
    getStatusLabel,
    getStatusType
  }
}
