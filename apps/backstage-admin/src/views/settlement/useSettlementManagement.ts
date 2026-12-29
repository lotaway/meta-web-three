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

export const useSettlementManagement = () => {
const listQuery = reactive<SettlementQueryParam>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  status: undefined,
  merchantId: undefined,
  startDate: undefined,
  endDate: undefined
})

const list = ref<SettlementOrder[]>([])
const total = ref(0)
const listLoading = ref(false)

const activeTab = ref('list')
const detailLoading = ref(false)
const currentSettlement = ref<SettlementOrder | null>(null)

const dialogVisible = ref(false)
const dialogLoading = ref(false)
const dialogTitle = ref('')

const formData = reactive<SettlementRequest>({
  settlementNo: '',
  orderNo: '',
  merchantId: 0,
  merchantName: '',
  orderAmount: 0,
  commissionRate: 0.05
})

const statusOptions = [
  { value: '', label: 'common.all' },
  { value: SettlementStatus.PENDING, label: 'settlement.status.pending' },
  { value: SettlementStatus.CONFIRMED, label: 'settlement.status.confirmed' },
  { value: SettlementStatus.PROCESSING, label: 'settlement.status.processing' },
  { value: SettlementStatus.COMPLETED, label: 'settlement.status.completed' },
  { value: SettlementStatus.FAILED, label: 'settlement.status.failed' },
  { value: SettlementStatus.CANCELLED, label: 'settlement.status.cancelled' }
]

const buildSettlementQuery = (): SettlementQueryParam => {
  const params: SettlementQueryParam = {
    pageNum: listQuery.pageNum,
    pageSize: listQuery.pageSize
  }
  if (listQuery.status) params.status = listQuery.status
  if (listQuery.merchantId) params.merchantId = listQuery.merchantId
  if (listQuery.startDate) params.startDate = listQuery.startDate
  if (listQuery.endDate) params.endDate = listQuery.endDate
  return params
}

const getList = async () => {
  listLoading.value = true
  try {
    const response = await getSettlementListAPI(buildSettlementQuery())
    list.value = response.data.list || []
    total.value = response.data.total || 0
  } catch (error) {
    console.error('Failed to load settlement list:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    listLoading.value = false
  }
}

const handleSearch = () => {
  listQuery.pageNum = 1
  getList()
}

const handleReset = () => {
  listQuery.status = undefined
  listQuery.merchantId = undefined
  listQuery.startDate = undefined
  listQuery.endDate = undefined
  listQuery.pageNum = 1
  getList()
}

const handleView = async (row: SettlementOrder) => {
  detailLoading.value = true
  try {
    const response = await getSettlementDetailAPI(row.id)
    currentSettlement.value = response.data
    activeTab.value = 'detail'
  } catch (error) {
    console.error('Failed to load settlement detail:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    detailLoading.value = false
  }
}

const handleAdd = () => {
  formData.settlementNo = `ST${Date.now()}`
  formData.orderNo = ''
  formData.merchantId = 0
  formData.merchantName = ''
  formData.orderAmount = 0
  formData.commissionRate = 0.05
  dialogTitle.value = t('settlement.create')
  dialogVisible.value = true
}

const handleSubmit = async () => {
  dialogLoading.value = true
  try {
    await createSettlementAPI(formData)
    ElMessage.success(t('common.createSuccess'))
    dialogVisible.value = false
    getList()
  } catch (error) {
    console.error('Failed to create settlement:', error)
    ElMessage.error(t('common.createFailed'))
  } finally {
    dialogLoading.value = false
  }
}

const handleConfirm = async (row: SettlementOrder | null) => {
  if (!row) return
  try {
    await ElMessageBox.confirm(t('settlement.confirmMsg'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await confirmSettlementAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    getList()
  } catch (error: unknown) {
    if (error !== 'cancel') {
      console.error('Failed to confirm settlement:', error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

const handleProcess = async (row: SettlementOrder | null) => {
  if (!row) return
  try {
    await ElMessageBox.confirm(t('settlement.processMsg'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await processSettlementAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    getList()
  } catch (error: unknown) {
    if (error !== 'cancel') {
      console.error('Failed to process settlement:', error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

const handleComplete = async (row: SettlementOrder | null) => {
  if (!row) return
  try {
    await ElMessageBox.confirm(t('settlement.completeMsg'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await completeSettlementAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    getList()
  } catch (error: unknown) {
    if (error !== 'cancel') {
      console.error('Failed to complete settlement:', error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

const handleFail = async (row: SettlementOrder | null) => {
  if (!row) return
  try {
    const { value: reason } = await ElMessageBox.prompt(t('settlement.failReason'), t('settlement.fail'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      inputPattern: /.+/,
      inputErrorMessage: 'Reason is required'
    })
    await failSettlementAPI(row.id, reason)
    ElMessage.success(t('message.operationSuccess'))
    getList()
  } catch (error: unknown) {
    if (error !== 'cancel') {
      console.error('Failed to fail settlement:', error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

const handleCancel = async (row: SettlementOrder | null) => {
  if (!row) return
  try {
    await ElMessageBox.confirm(t('settlement.cancelMsg'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await cancelSettlementAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    getList()
  } catch (error: unknown) {
    if (error !== 'cancel') {
      console.error('Failed to cancel settlement:', error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

const handleRefund = async (row: SettlementOrder | null) => {
  if (!row) return
  try {
    const { value: amount } = await ElMessageBox.prompt(t('settlement.refundAmount'), t('settlement.refund'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      inputPattern: /^\d+(\.\d{1,2})?$/,
      inputErrorMessage: t('settlement.invalidAmount')
    })
    await refundSettlementAPI(row.id, parseFloat(amount))
    ElMessage.success(t('message.operationSuccess'))
    getList()
  } catch (error: unknown) {
    if (error !== 'cancel') {
      console.error('Failed to refund settlement:', error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

const handleBack = () => {
  activeTab.value = 'list'
  currentSettlement.value = null
}

const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
  const statusMap: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    PENDING: 'info',
    CONFIRMED: 'primary',
    PROCESSING: 'warning',
    COMPLETED: 'success',
    FAILED: 'danger',
    CANCELLED: 'info'
  }
  return statusMap[status] || 'info'
}

const getStatusText = (status: string) => {
  return t(SettlementStatusText[status] || status)
}

onMounted(() => {
  getList()
})

  return {
    listQuery,
    list,
    total,
    listLoading,
    activeTab,
    detailLoading,
    currentSettlement,
    dialogVisible,
    dialogLoading,
    dialogTitle,
    formData,
    statusOptions,
    buildSettlementQuery,
    getList,
    handleSearch,
    handleReset,
    handleView,
    handleAdd,
    handleSubmit,
    handleConfirm,
    handleProcess,
    handleComplete,
    handleFail,
    handleCancel,
    handleRefund,
    handleBack,
    getStatusType,
    getStatusText
  }
}
