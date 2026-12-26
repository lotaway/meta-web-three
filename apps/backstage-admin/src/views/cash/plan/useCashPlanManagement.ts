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

const handlePeriodChange = () => {
  const annual = /^FY(\\d{4})$/.exec(planForm.period)
  const quarterly = /^Q([1-4])_(\\d{4})$/.exec(planForm.period)
  const monthly = /^M(\\d{4})_(0[1-9]|1[0-2])$/.exec(planForm.period)
  const weekly = /^W(\\d{4})_(0[1-9]|[1-4][0-9]|5[0-3])$/.exec(planForm.period)
  let start: Date
  let end: Date
  if (annual) {
    const year = Number(annual[1])
    start = new Date(year, 0, 1)
    end = new Date(year, 11, 31)
  } else if (quarterly) {
    const year = Number(quarterly[2])
    const month = (Number(quarterly[1]) - 1) * 3
    start = new Date(year, month, 1)
    end = new Date(year, month + 3, 0)
  } else if (monthly) {
    const year = Number(monthly[1])
    const month = Number(monthly[2])
    start = new Date(year, month - 1, 1)
    end = new Date(year, month, 0)
  } else if (weekly) {
    const year = Number(weekly[1])
    const week = Number(weekly[2])
    start = new Date(year, 0, 4)
    start.setDate(start.getDate() - ((start.getDay() + 6) % 7) + (week - 1) * 7)
    end = new Date(start)
    end.setDate(start.getDate() + 6)
  } else {
    return
  }
  const format = (date: Date) => `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`
  planForm.startDate = format(start)
  planForm.endDate = format(end)
}

const handlePlanTypeChange = () => {
  planForm.period = periodOptions.value.find(period => period.includes(String(currentYear))) || periodOptions.value[0] || ''
  handlePeriodChange()
}

const getList = async () => {
  listLoading.value = true
  try {
    const params: Record<string, any> = {}
    if (listQuery.status) params.status = listQuery.status
    
    const response = await listCashPlansAPI(params)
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

const handleCreate = async () => {
  if (!planForm.planCode.trim() || !planForm.planName.trim() || !planForm.type
      || !planForm.period || !planForm.startDate || !planForm.endDate
      || planForm.startDate > planForm.endDate) {
    ElMessage.warning(t('cash.plan.requiredFields'))
    return
  }
  if (planForm.lines.length === 0) {
    ElMessage.warning(t('cash.plan.linesRequired'))
    return
  }
  const invalidLine = planForm.lines.some(line =>
    !line.categoryCode.trim() || !line.categoryName.trim()
    || !line.plannedDate || line.plannedAmount < 0
    || line.plannedDate < planForm.startDate || line.plannedDate > planForm.endDate
  )
  if (invalidLine) {
    ElMessage.warning(t('cash.plan.invalidLine'))
    return
  }
  saveLoading.value = true
  try {
    const payload = {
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
    }
    if (editingId.value === null) {
      await createCashPlanAPI(payload)
      ElMessage.success(t('cash.plan.createSuccess'))
    } else {
      await updateCashPlanAPI(editingId.value, {
        planName: planForm.planName,
        startDate: planForm.startDate,
        endDate: planForm.endDate,
        remark: planForm.remark,
        lines: planForm.lines
      })
      ElMessage.success(t('cash.plan.updateSuccess'))
    }
    dialogVisible.value = false
    await getList()
  } catch (error) {
    console.error('Failed to save cash plan:', error)
    ElMessage.error(editingId.value === null ? t('cash.plan.createFailed') : t('cash.plan.updateFailed'))
  } finally {
    saveLoading.value = false
  }
}

const handleEdit = (row: CashPlan) => {
  if (row.status !== 'DRAFT') return
  editingId.value = row.id
  Object.assign(planForm, {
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
      categoryCode: line.categoryCode,
      categoryName: line.categoryName,
      flowDirection: line.flowDirection,
      plannedAmount: line.plannedAmount,
      plannedDate: line.plannedDate,
      remark: line.remark || ''
    }))
  })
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
