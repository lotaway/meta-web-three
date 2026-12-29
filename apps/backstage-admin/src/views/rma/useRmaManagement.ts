import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { getErrorMessage } from '@/utils/errorBoundary'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  getRmaListAPI,
  getRmaByIdAPI,
  createRmaAPI,
  submitRmaForInspectionAPI,
  recordRmaInspectionAPI,
  makeRmaDispositionAPI,
  executeRmaDispositionAPI,
  cancelRmaAPI,
  type RmaOrder,
  type RmaQueryParam,
  type RmaInspection,
  type RmaDisposition
} from '@/apis/rma'
import { DISPOSITION_TYPE, RMA_STATUS, STATUS_TAG_TYPE_MAP, type TagType } from './constants'

export const useRmaManagement = () => {
const { t } = useI18n()
const listQuery = ref<RmaQueryParam>({ pageNum: 1, pageSize: 10 })
const list = ref<RmaOrder[]>([])
const listLoading = ref(true)
const total = ref(0)
const dialogVisible = ref(false)
const dialogTitle = ref('')
const dialogLoading = ref(false)
const detailVisible = ref(false)
const detailLoading = ref(false)
const detailData = ref<RmaOrder | null>(null)
const inspectionVisible = ref(false)
const dispositionVisible = ref(false)
const currentRmaId = ref<number | null>(null)
const actionLoading = ref(false)
const statusOptions = computed(() => [
  { label: t('rma.statusPENDING'), value: RMA_STATUS.PENDING },
  { label: t('rma.statusAWAITING_INSPECTION'), value: RMA_STATUS.AWAITING_INSPECTION },
  { label: t('rma.statusINSPECTED'), value: RMA_STATUS.INSPECTED },
  { label: t('rma.statusAWAITING_DISPOSITION'), value: RMA_STATUS.AWAITING_DISPOSITION },
  { label: t('rma.statusDISPOSED'), value: RMA_STATUS.DISPOSED },
  { label: t('rma.statusCOMPLETED'), value: RMA_STATUS.COMPLETED },
  { label: t('rma.statusCANCELLED'), value: RMA_STATUS.CANCELLED }
])

let disposed = false
let listRequestId = 0
let detailRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  detailRequestId += 1
})

const isValidId = (id: unknown): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const isDismissed = (error: unknown) => error === 'cancel' || error === 'close'

const getList = async () => {
  const requestId = ++listRequestId
  const params = { ...listQuery.value }
  listLoading.value = true
  try {
    const response = await getRmaListAPI(params)
    if (disposed || requestId !== listRequestId) return
    list.value = response.data.records ?? []
    total.value = response.data.total ?? 0
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load RMA orders:', error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

const handleSearch = () => {
  listQuery.value.pageNum = 1
  getList()
}

const handleReset = () => {
  listQuery.value = { pageNum: 1, pageSize: 10 }
  getList()
}

const handlePageChange = (page: number) => {
  listQuery.value.pageNum = page
  getList()
}

const handleSizeChange = (size: number) => {
  listQuery.value.pageNum = 1
  listQuery.value.pageSize = size
  getList()
}

const handleAdd = () => {
  currentRmaId.value = null
  dialogTitle.value = t('rma.createRma')
  dialogVisible.value = true
}

type RmaFormData = {
  orderNo: string
  returnType: string
  customerId: number | undefined
  customerName: string
  contactPhone: string
  reasonCode: string
  reasonDescription: string
  warehouseId: number | undefined
  items: Array<{ skuCode: string; skuName: string; expectedQuantity: number; unitPrice: number }>
}

const isValidRmaItem = (item: RmaFormData['items'][number]) =>
  Boolean(item.skuCode.trim() && item.skuName.trim()) &&
  Number.isSafeInteger(item.expectedQuantity) &&
  item.expectedQuantity > 0 &&
  Number.isFinite(item.unitPrice) &&
  item.unitPrice >= 0

const hasValidRmaFields = (form: RmaFormData) =>
  Boolean(form.orderNo.trim() && form.returnType && isValidId(form.customerId) && form.customerName.trim()) &&
  (form.warehouseId === undefined || form.warehouseId === null || isValidId(form.warehouseId))

const validateRmaForm = (form: RmaFormData) => {
  const validItems = form.items.length > 0 && form.items.every(isValidRmaItem)
  if (hasValidRmaFields(form) && validItems) return true
  ElMessage.warning(t('rma.fillRequiredFields'))
  return false
}

const buildRmaPayload = (form: RmaFormData) => ({
  orderNo: form.orderNo.trim(),
  returnType: form.returnType,
  customerId: String(form.customerId),
  customerName: form.customerName.trim(),
  contactPhone: form.contactPhone.trim() || undefined,
  reasonCode: form.reasonCode.trim(),
  reasonDescription: form.reasonDescription.trim() || undefined,
  warehouseId: form.warehouseId ?? undefined,
  items: form.items.map(item => ({
    ...item,
    skuCode: item.skuCode.trim(),
    skuName: item.skuName.trim()
  }))
})

const handleSubmit = async (form: RmaFormData) => {
  if (dialogLoading.value || !validateRmaForm(form)) return
  dialogLoading.value = true
  try {
    await createRmaAPI(buildRmaPayload(form))
    if (disposed) return
    ElMessage.success(t('rma.createSuccess'))
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to create RMA order:', error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const loadRmaDetail = async (id: number, requestId: number) => {
  try {
    const response = await getRmaByIdAPI(id)
    if (disposed || requestId !== detailRequestId) return
    detailData.value = response.data
    detailVisible.value = true
  } catch (error: unknown) {
    if (disposed || requestId !== detailRequestId) return
    console.error('Failed to load RMA detail:', error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
  } finally {
    if (!disposed && requestId === detailRequestId) detailLoading.value = false
  }
}

const handleView = async (row: RmaOrder) => {
  if (!isValidId(row.id)) return ElMessage.warning(t('rma.invalidRmaId'))
  const requestId = ++detailRequestId
  detailVisible.value = false
  detailData.value = null
  detailLoading.value = true
  await loadRmaDetail(row.id, requestId)
}

const runRmaAction = async (
  row: RmaOrder,
  confirmKey: string,
  successKey: string,
  action: (id: number) => Promise<unknown>
) => {
  if (!isValidId(row.id) || actionLoading.value) {
    if (!isValidId(row.id)) ElMessage.warning(t('rma.invalidRmaId'))
    return
  }
  const id = row.id
  actionLoading.value = true
  try {
    await ElMessageBox.confirm(t(confirmKey), t('common.confirm'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await action(id)
    if (disposed) return
    ElMessage.success(t(successKey))
    await getList()
  } catch (error: unknown) {
    if (disposed || isDismissed(error)) return
    console.error('Failed to process RMA order:', error)
    ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
  } finally {
    if (!disposed) actionLoading.value = false
  }
}

const handleSubmitInspection = (row: RmaOrder) =>
  runRmaAction(row, 'rma.confirmSubmitInspection', 'rma.submitSuccess', submitRmaForInspectionAPI)

const handleRecordInspection = (row: RmaOrder) => {
  if (!isValidId(row.id)) {
    ElMessage.warning(t('rma.invalidRmaId'))
    return
  }
  currentRmaId.value = row.id
  inspectionVisible.value = true
}

const getInspectionValidationError = (form: Omit<RmaInspection, 'rmaId'>) => {
  if (!form.inspector.trim() || !form.result.trim()) return 'rma.fillInspectionFields'
  const inspected = form.totalInspected ?? 0
  const passed = form.totalPassed ?? 0
  const failed = form.totalFailed ?? 0
  return Number.isSafeInteger(inspected) && inspected > 0 &&
    Number.isSafeInteger(passed) && passed >= 0 &&
    Number.isSafeInteger(failed) && failed >= 0 &&
    passed + failed <= inspected ? null : 'rma.invalidInspectionCounts'
}

const saveInspection = async (rmaId: number, form: Omit<RmaInspection, 'rmaId'>) => {
  await recordRmaInspectionAPI(rmaId, { ...form, rmaId })
  if (disposed) return
  ElMessage.success(t('rma.recordSuccess'))
  inspectionVisible.value = false
  await getList()
}

const submitInspection = async (form: Omit<RmaInspection, 'rmaId'>) => {
  const rmaId = currentRmaId.value
  if (!isValidId(rmaId) || dialogLoading.value) return
  const validationError = getInspectionValidationError(form)
  if (validationError) return ElMessage.warning(t(validationError))
  dialogLoading.value = true
  try {
    await saveInspection(rmaId, form)
  } catch (error: unknown) {
    if (!disposed) reportInspectionFailure(error)
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const reportInspectionFailure = (error: unknown) => {
  console.error('Failed to record inspection:', error)
  ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
}

const handleMakeDisposition = (row: RmaOrder) => {
  if (!isValidId(row.id)) {
    ElMessage.warning(t('rma.invalidRmaId'))
    return
  }
  currentRmaId.value = row.id
  dispositionVisible.value = true
}

const getDispositionValidationError = (form: Omit<RmaDisposition, 'rmaId'>) => {
  if (!form.dispositionType.trim() || !form.dispositionBy?.trim()) return 'rma.fillDispositionFields'
  if (form.refundAmount !== undefined && (!Number.isFinite(form.refundAmount) || form.refundAmount < 0)) {
    return 'rma.invalidRefundAmount'
  }
  if (form.dispositionType === DISPOSITION_TYPE.REPLACEMENT &&
      (!form.replacementSkuCode?.trim() || !Number.isSafeInteger(form.replacementQuantity) || (form.replacementQuantity ?? 0) <= 0)) {
    return 'rma.invalidReplacementData'
  }
  return null
}

const saveDisposition = async (
  rmaId: number,
  form: Omit<RmaDisposition, 'rmaId'>,
  dispositionBy: string
) => {
  await makeRmaDispositionAPI(rmaId, { ...form, dispositionBy, rmaId })
  if (disposed) return
  ElMessage.success(t('rma.dispositionSuccess'))
  dispositionVisible.value = false
  await getList()
}

const submitDisposition = async (form: Omit<RmaDisposition, 'rmaId'>) => {
  const rmaId = currentRmaId.value
  if (!isValidId(rmaId) || dialogLoading.value) return
  const validationError = getDispositionValidationError(form)
  if (validationError) return ElMessage.warning(t(validationError))
  const dispositionBy = form.dispositionBy?.trim()
  if (!dispositionBy) return ElMessage.warning(t('rma.fillDispositionFields'))
  dialogLoading.value = true
  try {
    await saveDisposition(rmaId, form, dispositionBy)
  } catch (error: unknown) {
    if (!disposed) reportDispositionFailure(error)
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const reportDispositionFailure = (error: unknown) => {
  console.error('Failed to make disposition:', error)
  ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
}

const handleExecuteDisposition = (row: RmaOrder) =>
  runRmaAction(row, 'rma.confirmExecuteDisposition', 'rma.executeSuccess', executeRmaDispositionAPI)

const handleCancel = (row: RmaOrder) =>
  runRmaAction(row, 'rma.confirmCancel', 'rma.cancelSuccess', cancelRmaAPI)

const getStatusType = (status: string): TagType =>
  STATUS_TAG_TYPE_MAP[status] || 'info'

const getStatusLabel = (status: string) =>
  t(`rma.status${status}`)

const formatAmount = (amount?: number) =>
  amount === undefined || amount === null ? '-' : amount.toFixed(2)

onMounted(getList)

  return {
    t,
    listQuery,
    list,
    listLoading,
    total,
    dialogVisible,
    dialogTitle,
    dialogLoading,
    detailVisible,
    detailLoading,
    detailData,
    inspectionVisible,
    dispositionVisible,
    actionLoading,
    statusOptions,
    handleSearch,
    handleReset,
    handlePageChange,
    handleSizeChange,
    handleAdd,
    handleSubmit,
    handleView,
    handleSubmitInspection,
    handleRecordInspection,
    submitInspection,
    handleMakeDisposition,
    submitDisposition,
    handleExecuteDisposition,
    handleCancel,
    getStatusType,
    getStatusLabel,
    formatAmount,
    RMA_STATUS
  }

}
