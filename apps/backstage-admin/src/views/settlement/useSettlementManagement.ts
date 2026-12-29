import { ref, onMounted, reactive } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  getSettlementListAPI,
  getSettlementDetailAPI,
  createSettlementAPI,
  confirmSettlementAPI,
  processSettlementAPI,
  completeSettlementAPI,
  failSettlementAPI,
  cancelSettlementAPI,
  refundSettlementAPI,
  type SettlementOrder,
  type SettlementQueryParam,
  type SettlementRequest,
  SettlementStatus,
  SettlementStatusText
} from '@/apis/settlement'
import { DEFAULT_PAGE_SIZE } from '@/constants'
import { getErrorMessage } from '@/utils/errorBoundary'
import { t } from '@/locales'

const statusOptions = [
  { value: '', label: 'common.all' },
  { value: SettlementStatus.PENDING, label: 'settlement.status.pending' },
  { value: SettlementStatus.CONFIRMED, label: 'settlement.status.confirmed' },
  { value: SettlementStatus.PROCESSING, label: 'settlement.status.processing' },
  { value: SettlementStatus.COMPLETED, label: 'settlement.status.completed' },
  { value: SettlementStatus.FAILED, label: 'settlement.status.failed' },
  { value: SettlementStatus.CANCELLED, label: 'settlement.status.cancelled' }
]

function createSettlementQueryState() {
  return reactive<SettlementQueryParam>({
    pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, status: undefined,
    merchantId: undefined, startDate: undefined, endDate: undefined
  })
}

function createSettlementViewState() {
  return {
    list: ref<SettlementOrder[]>([]),
    total: ref(0),
    listLoading: ref(false),
    activeTab: ref('list'),
    detailLoading: ref(false),
    currentSettlement: ref<SettlementOrder | null>(null)
  }
}

function createSettlementFormState() {
  return {
    dialogVisible: ref(false),
    dialogLoading: ref(false),
    dialogTitle: ref(''),
    formData: reactive<SettlementRequest>({
      settlementNo: '', orderNo: '', merchantId: 0, merchantName: '', orderAmount: 0, commissionRate: 0.05
    })
  }
}

function createSettlementState() {
  return {
    listQuery: createSettlementQueryState(),
    ...createSettlementViewState(),
    ...createSettlementFormState(),
    statusOptions
  }
}

type SettlementState = ReturnType<typeof createSettlementState>

function buildSettlementQuery(state: SettlementState): SettlementQueryParam {
  const params: SettlementQueryParam = { pageNum: state.listQuery.pageNum, pageSize: state.listQuery.pageSize }
  if (state.listQuery.status) params.status = state.listQuery.status
  if (state.listQuery.merchantId) params.merchantId = state.listQuery.merchantId
  if (state.listQuery.startDate) params.startDate = state.listQuery.startDate
  if (state.listQuery.endDate) params.endDate = state.listQuery.endDate
  return params
}

async function loadSettlementList(state: SettlementState) {
  state.listLoading.value = true
  try {
    const response = await getSettlementListAPI(buildSettlementQuery(state))
    state.list.value = response.data.list || []
    state.total.value = response.data.total || 0
  } catch (error: unknown) {
    console.error('Failed to load settlement list:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    state.listLoading.value = false
  }
}

async function loadSettlementDetail(state: SettlementState, row: SettlementOrder) {
  state.detailLoading.value = true
  try {
    const response = await getSettlementDetailAPI(row.id)
    state.currentSettlement.value = response.data
    state.activeTab.value = 'detail'
  } catch (error: unknown) {
    console.error('Failed to load settlement detail:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    state.detailLoading.value = false
  }
}

function createSettlementListActions(state: SettlementState) {
  const getList = () => loadSettlementList(state)
  const handleSearch = () => { state.listQuery.pageNum = 1; void getList() }
  const handleReset = () => {
    state.listQuery.status = undefined
    state.listQuery.merchantId = undefined
    state.listQuery.startDate = undefined
    state.listQuery.endDate = undefined
    state.listQuery.pageNum = 1
    void getList()
  }
  const handleView = (row: SettlementOrder) => loadSettlementDetail(state, row)
  return { buildSettlementQuery: () => buildSettlementQuery(state), getList, handleSearch, handleReset, handleView }
}

function resetSettlementForm(state: SettlementState) {
  state.formData.settlementNo = `ST${Date.now()}`
  state.formData.orderNo = ''
  state.formData.merchantId = 0
  state.formData.merchantName = ''
  state.formData.orderAmount = 0
  state.formData.commissionRate = 0.05
}

async function submitSettlementForm(state: SettlementState, getList: () => Promise<void>) {
  state.dialogLoading.value = true
  try {
    await createSettlementAPI(state.formData)
    ElMessage.success(t('common.createSuccess'))
    state.dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    console.error('Failed to create settlement:', error)
    ElMessage.error(t('common.createFailed'))
  } finally {
    state.dialogLoading.value = false
  }
}

function createSettlementFormActions(state: SettlementState, getList: () => Promise<void>) {
  const handleAdd = () => {
    resetSettlementForm(state)
    state.dialogTitle.value = t('settlement.create')
    state.dialogVisible.value = true
  }
  const handleSubmit = () => submitSettlementForm(state, getList)
  return { handleAdd, handleSubmit }
}

async function runSettlementAction(row: SettlementOrder | null, action: (id: number) => Promise<unknown>, message: string, operation: string, getList: () => Promise<void>) {
  if (!row) return
  try {
    await ElMessageBox.confirm(t(message), t('common.warning'), {
      confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning'
    })
    await action(row.id)
    ElMessage.success(t('message.operationSuccess'))
    await getList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error(`Failed to ${operation} settlement:`, error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

interface SettlementPromptConfig {
  message: string
  title: string
  inputPattern: RegExp
  inputErrorMessage: string
}

interface SettlementPromptActionContext {
  row: SettlementOrder | null
  config: SettlementPromptConfig
  action: (id: number, value: string) => Promise<unknown>
  operation: string
  getList: () => Promise<void>
}

async function runSettlementPromptAction({ row, config, action, operation, getList }: SettlementPromptActionContext) {
  if (!row) return
  try {
    const { value } = await ElMessageBox.prompt(t(config.message), t(config.title), {
      confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'),
      inputPattern: config.inputPattern, inputErrorMessage: config.inputErrorMessage
    })
    await action(row.id, value)
    ElMessage.success(t('message.operationSuccess'))
    await getList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error(`Failed to ${operation} settlement:`, error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

function createSettlementWorkflowActions(getList: () => Promise<void>) {
  const handleConfirm = (row: SettlementOrder | null) => runSettlementAction(row, confirmSettlementAPI, 'settlement.confirmMsg', 'confirm', getList)
  const handleProcess = (row: SettlementOrder | null) => runSettlementAction(row, processSettlementAPI, 'settlement.processMsg', 'process', getList)
  const handleComplete = (row: SettlementOrder | null) => runSettlementAction(row, completeSettlementAPI, 'settlement.completeMsg', 'complete', getList)
  const handleCancel = (row: SettlementOrder | null) => runSettlementAction(row, cancelSettlementAPI, 'settlement.cancelMsg', 'cancel', getList)
  const handleFail = (row: SettlementOrder | null) => runSettlementPromptAction({ row, config: {
    message: 'settlement.failReason', title: 'settlement.fail', inputPattern: /.+/, inputErrorMessage: 'Reason is required'
  }, action: (id, reason) => failSettlementAPI(id, reason), operation: 'fail', getList })
  const handleRefund = (row: SettlementOrder | null) => runSettlementPromptAction({
    row,
    config: { message: 'settlement.refundAmount', title: 'settlement.refund', inputPattern: /^\d+(\.\d{1,2})?$/, inputErrorMessage: t('settlement.invalidAmount') },
    action: (id, amount) => refundSettlementAPI(id, parseFloat(amount)),
    operation: 'refund',
    getList
  })
  return { handleConfirm, handleProcess, handleComplete, handleFail, handleCancel, handleRefund }
}

function createSettlementDisplayActions(state: SettlementState) {
  const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
    const statusMap: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
      PENDING: 'info', CONFIRMED: 'primary', PROCESSING: 'warning',
      COMPLETED: 'success', FAILED: 'danger', CANCELLED: 'info'
    }
    return statusMap[status] || 'info'
  }
  const getStatusText = (status: string) => t(SettlementStatusText[status] || status)
  const handleBack = () => {
    state.activeTab.value = 'list'
    state.currentSettlement.value = null
  }
  return { getStatusType, getStatusText, handleBack }
}

export const useSettlementManagement = () => {
  const state = createSettlementState()
  const listActions = createSettlementListActions(state)
  const formActions = createSettlementFormActions(state, listActions.getList)
  const workflowActions = createSettlementWorkflowActions(listActions.getList)
  const displayActions = createSettlementDisplayActions(state)
  onMounted(() => { void listActions.getList() })
  return { ...state, ...listActions, ...formActions, ...workflowActions, ...displayActions }
}
