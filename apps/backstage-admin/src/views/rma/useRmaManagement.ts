import { computed, onBeforeUnmount, onMounted, ref, type Ref } from 'vue'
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

type Translate = ReturnType<typeof useI18n>['t']
type DisposedRef = Ref<boolean>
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

function useRmaListState() {
  const listQuery = ref<RmaQueryParam>({ pageNum: 1, pageSize: 10 })
  const list = ref<RmaOrder[]>([])
  const listLoading = ref(true)
  const total = ref(0)
  return { listQuery, list, listLoading, total }
}

function useRmaDialogState() {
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
  return {
    dialogVisible, dialogTitle, dialogLoading, detailVisible, detailLoading,
    detailData, inspectionVisible, dispositionVisible, currentRmaId, actionLoading
  }
}

function useRmaState(t: Translate) {
  const statusOptions = computed(() => [
    { label: t('rma.statusPENDING'), value: RMA_STATUS.PENDING },
    { label: t('rma.statusAWAITING_INSPECTION'), value: RMA_STATUS.AWAITING_INSPECTION },
    { label: t('rma.statusINSPECTED'), value: RMA_STATUS.INSPECTED },
    { label: t('rma.statusAWAITING_DISPOSITION'), value: RMA_STATUS.AWAITING_DISPOSITION },
    { label: t('rma.statusDISPOSED'), value: RMA_STATUS.DISPOSED },
    { label: t('rma.statusCOMPLETED'), value: RMA_STATUS.COMPLETED },
    { label: t('rma.statusCANCELLED'), value: RMA_STATUS.CANCELLED }
  ])
  return { ...useRmaListState(), ...useRmaDialogState(), statusOptions }
}

type RmaState = ReturnType<typeof useRmaState>

function isValidId(id: unknown): id is number {
  return typeof id === 'number' && Number.isSafeInteger(id) && id > 0
}

function isDismissed(error: unknown) {
  return error === 'cancel' || error === 'close'
}

function reportRmaFailure(error: unknown, t: Translate, messageKey = 'message.operationFailed') {
  console.error('RMA operation failed:', error)
  ElMessage.error(getErrorMessage(error, t(messageKey)))
}

function useRmaListLoader(disposed: DisposedRef, state: RmaState, t: Translate) {
  let requestId = 0
  const getList = async () => {
    const currentRequestId = ++requestId
    const params = { ...state.listQuery.value }
    state.listLoading.value = true
    try {
      const response = await getRmaListAPI(params)
      if (disposed.value || currentRequestId !== requestId) return
      state.list.value = response.data.records ?? []
      state.total.value = response.data.total ?? 0
    } catch (error: unknown) {
      if (!disposed.value && currentRequestId === requestId) reportRmaFailure(error, t)
    } finally {
      if (!disposed.value && currentRequestId === requestId) state.listLoading.value = false
    }
  }
  return getList
}

function useRmaListActions(state: RmaState, getList: () => Promise<void>) {
  const handleSearch = () => { state.listQuery.value.pageNum = 1; void getList() }
  const handleReset = () => {
    state.listQuery.value = { pageNum: 1, pageSize: 10 }
    void getList()
  }
  const handlePageChange = (page: number) => { state.listQuery.value.pageNum = page; void getList() }
  const handleSizeChange = (size: number) => {
    state.listQuery.value.pageNum = 1
    state.listQuery.value.pageSize = size
    void getList()
  }
  return { handleSearch, handleReset, handlePageChange, handleSizeChange }
}

function isValidRmaItem(item: RmaFormData['items'][number]) {
  return Boolean(item.skuCode.trim() && item.skuName.trim()) &&
    Number.isSafeInteger(item.expectedQuantity) && item.expectedQuantity > 0 &&
    Number.isFinite(item.unitPrice) && item.unitPrice >= 0
}

function hasValidRmaFields(form: RmaFormData) {
  return Boolean(form.orderNo.trim() && form.returnType && isValidId(form.customerId) && form.customerName.trim()) &&
    (form.warehouseId === undefined || form.warehouseId === null || isValidId(form.warehouseId))
}

function validateRmaForm(form: RmaFormData, t: Translate) {
  if (hasValidRmaFields(form) && form.items.length > 0 && form.items.every(isValidRmaItem)) return true
  ElMessage.warning(t('rma.fillRequiredFields'))
  return false
}

function buildRmaPayload(form: RmaFormData) {
  return {
    orderNo: form.orderNo.trim(),
    returnType: form.returnType,
    customerId: String(form.customerId),
    customerName: form.customerName.trim(),
    contactPhone: form.contactPhone.trim() || undefined,
    reasonCode: form.reasonCode.trim(),
    reasonDescription: form.reasonDescription.trim() || undefined,
    warehouseId: form.warehouseId ?? undefined,
    items: form.items.map(item => ({ ...item, skuCode: item.skuCode.trim(), skuName: item.skuName.trim() }))
  }
}

function useRmaAddAction(state: RmaState, t: Translate) {
  return () => {
    state.currentRmaId.value = null
    state.dialogTitle.value = t('rma.createRma')
    state.dialogVisible.value = true
  }
}

function useRmaSubmitAction(state: RmaState, disposed: DisposedRef, getList: () => Promise<void>, t: Translate) {
  return async (form: RmaFormData) => {
    if (state.dialogLoading.value || !validateRmaForm(form, t)) return
    state.dialogLoading.value = true
    try {
      await createRmaAPI(buildRmaPayload(form))
      if (disposed.value) return
      ElMessage.success(t('rma.createSuccess'))
      state.dialogVisible.value = false
      await getList()
    } catch (error: unknown) {
      if (!disposed.value) reportRmaFailure(error, t)
    } finally {
      if (!disposed.value) state.dialogLoading.value = false
    }
  }
}

function useRmaCreateActions(state: RmaState, disposed: DisposedRef, getList: () => Promise<void>, t: Translate) {
  return {
    handleAdd: useRmaAddAction(state, t),
    handleSubmit: useRmaSubmitAction(state, disposed, getList, t)
  }
}

function useRmaDetailLoader(state: RmaState, disposed: DisposedRef, t: Translate) {
  const requestId = ref(0)
  const loadRmaDetail = async (id: number, currentRequestId: number) => {
    try {
      const response = await getRmaByIdAPI(id)
      if (disposed.value || currentRequestId !== requestId.value) return
      state.detailData.value = response.data
      state.detailVisible.value = true
    } catch (error: unknown) {
      if (!disposed.value && currentRequestId === requestId.value) reportRmaFailure(error, t)
    } finally {
      if (!disposed.value && currentRequestId === requestId.value) state.detailLoading.value = false
    }
  }
  return { requestId, loadRmaDetail }
}

function useRmaDetailActions(state: RmaState, disposed: DisposedRef, t: Translate) {
  const loader = useRmaDetailLoader(state, disposed, t)
  const handleView = async (row: RmaOrder) => {
    if (!isValidId(row.id)) return ElMessage.warning(t('rma.invalidRmaId'))
    const requestId = ++loader.requestId.value
    state.detailVisible.value = false
    state.detailData.value = null
    state.detailLoading.value = true
    await loader.loadRmaDetail(row.id, requestId)
  }
  return { handleView }
}

async function confirmRmaAction(confirmKey: string, t: Translate) {
  await ElMessageBox.confirm(t(confirmKey), t('common.confirm'), {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    type: 'warning'
  })
}

async function executeRmaAction(id: number, action: (id: number) => Promise<unknown>, successKey: string, getList: () => Promise<void>, disposed: DisposedRef, t: Translate) {
  await action(id)
  if (disposed.value) return
  ElMessage.success(t(successKey))
  await getList()
}

async function runRmaAction(row: RmaOrder, confirmKey: string, successKey: string, action: (id: number) => Promise<unknown>, state: RmaState, disposed: DisposedRef, getList: () => Promise<void>, t: Translate) {
  if (!isValidId(row.id)) return ElMessage.warning(t('rma.invalidRmaId'))
  if (state.actionLoading.value) return
  state.actionLoading.value = true
  try {
    await confirmRmaAction(confirmKey, t)
    await executeRmaAction(row.id, action, successKey, getList, disposed, t)
  } catch (error: unknown) {
    if (!disposed.value && !isDismissed(error)) reportRmaFailure(error, t)
  } finally {
    if (!disposed.value) state.actionLoading.value = false
  }
}

function useRmaOrderActions(state: RmaState, disposed: DisposedRef, getList: () => Promise<void>, t: Translate) {
  const handleSubmitInspection = (row: RmaOrder) => runRmaAction(row, 'rma.confirmSubmitInspection', 'rma.submitSuccess', submitRmaForInspectionAPI, state, disposed, getList, t)
  const handleExecuteDisposition = (row: RmaOrder) => runRmaAction(row, 'rma.confirmExecuteDisposition', 'rma.executeSuccess', executeRmaDispositionAPI, state, disposed, getList, t)
  const handleCancel = (row: RmaOrder) => runRmaAction(row, 'rma.confirmCancel', 'rma.cancelSuccess', cancelRmaAPI, state, disposed, getList, t)
  return { handleSubmitInspection, handleExecuteDisposition, handleCancel }
}

function getInspectionValidationError(form: Omit<RmaInspection, 'rmaId'>) {
  if (!form.inspector.trim() || !form.result.trim()) return 'rma.fillInspectionFields'
  const inspected = form.totalInspected ?? 0
  const passed = form.totalPassed ?? 0
  const failed = form.totalFailed ?? 0
  return Number.isSafeInteger(inspected) && inspected > 0 &&
    Number.isSafeInteger(passed) && passed >= 0 &&
    Number.isSafeInteger(failed) && failed >= 0 &&
    passed + failed <= inspected ? null : 'rma.invalidInspectionCounts'
}

async function saveInspection(rmaId: number, form: Omit<RmaInspection, 'rmaId'>, state: RmaState, disposed: DisposedRef, getList: () => Promise<void>, t: Translate) {
  await recordRmaInspectionAPI(rmaId, { ...form, rmaId })
  if (disposed.value) return
  ElMessage.success(t('rma.recordSuccess'))
  state.inspectionVisible.value = false
  await getList()
}

function useRmaInspectionDialogAction(state: RmaState, t: Translate) {
  return (row: RmaOrder) => {
    if (!isValidId(row.id)) return ElMessage.warning(t('rma.invalidRmaId'))
    state.currentRmaId.value = row.id
    state.inspectionVisible.value = true
  }
}

function useRmaInspectionSubmitAction(state: RmaState, disposed: DisposedRef, getList: () => Promise<void>, t: Translate) {
  return async (form: Omit<RmaInspection, 'rmaId'>) => {
    const rmaId = state.currentRmaId.value
    if (!isValidId(rmaId) || state.dialogLoading.value) return
    const validationError = getInspectionValidationError(form)
    if (validationError) return ElMessage.warning(t(validationError))
    state.dialogLoading.value = true
    try {
      await saveInspection(rmaId, form, state, disposed, getList, t)
    } catch (error: unknown) {
      if (!disposed.value) reportRmaFailure(error, t)
    } finally {
      if (!disposed.value) state.dialogLoading.value = false
    }
  }
}

function useRmaInspectionActions(state: RmaState, disposed: DisposedRef, getList: () => Promise<void>, t: Translate) {
  return {
    handleRecordInspection: useRmaInspectionDialogAction(state, t),
    submitInspection: useRmaInspectionSubmitAction(state, disposed, getList, t)
  }
}

function getDispositionValidationError(form: Omit<RmaDisposition, 'rmaId'>) {
  if (!form.dispositionType.trim() || !form.dispositionBy?.trim()) return 'rma.fillDispositionFields'
  if (form.refundAmount !== undefined && (!Number.isFinite(form.refundAmount) || form.refundAmount < 0)) return 'rma.invalidRefundAmount'
  if (form.dispositionType === DISPOSITION_TYPE.REPLACEMENT &&
      (!form.replacementSkuCode?.trim() || !Number.isSafeInteger(form.replacementQuantity) || (form.replacementQuantity ?? 0) <= 0)) {
    return 'rma.invalidReplacementData'
  }
  return null
}

async function saveDisposition(
  rmaId: number,
  form: Omit<RmaDisposition, 'rmaId'>,
  dispositionBy: string,
  state: RmaState,
  disposed: DisposedRef,
  getList: () => Promise<void>,
  t: Translate
) {
  await makeRmaDispositionAPI(rmaId, { ...form, dispositionBy, rmaId })
  if (disposed.value) return
  ElMessage.success(t('rma.dispositionSuccess'))
  state.dispositionVisible.value = false
  await getList()
}

function useRmaDispositionActions(state: RmaState, disposed: DisposedRef, getList: () => Promise<void>, t: Translate) {
  const submitDisposition = async (form: Omit<RmaDisposition, 'rmaId'>) => {
    const rmaId = state.currentRmaId.value
    if (!isValidId(rmaId) || state.dialogLoading.value) return
    const validationError = getDispositionValidationError(form)
    if (validationError) return ElMessage.warning(t(validationError))
    const dispositionBy = form.dispositionBy?.trim()
    if (!dispositionBy) return ElMessage.warning(t('rma.fillDispositionFields'))
    state.dialogLoading.value = true
    try {
      await saveDisposition(rmaId, form, dispositionBy, state, disposed, getList, t)
    } catch (error: unknown) {
      if (!disposed.value) reportRmaFailure(error, t)
    } finally {
      if (!disposed.value) state.dialogLoading.value = false
    }
  }
  return { submitDisposition }
}

function getStatusType(status: string): TagType {
  return STATUS_TAG_TYPE_MAP[status] || 'info'
}

function getStatusLabel(status: string, t: Translate) {
  return t(`rma.status${status}`)
}

function formatAmount(amount?: number) {
  return amount === undefined || amount === null ? '-' : amount.toFixed(2)
}

function useRmaLifecycle(disposed: DisposedRef, getList: () => Promise<void>) {
  onMounted(() => { void getList() })
  onBeforeUnmount(() => { disposed.value = true })
}

export const useRmaManagement = () => {
  const { t } = useI18n()
  const state = useRmaState(t)
  const disposed = ref(false)
  const getList = useRmaListLoader(disposed, state, t)
  const listActions = useRmaListActions(state, getList)
  const createActions = useRmaCreateActions(state, disposed, getList, t)
  const detailActions = useRmaDetailActions(state, disposed, t)
  const orderActions = useRmaOrderActions(state, disposed, getList, t)
  const inspectionActions = useRmaInspectionActions(state, disposed, getList, t)
  const dispositionActions = useRmaDispositionActions(state, disposed, getList, t)
  useRmaLifecycle(disposed, getList)
  return {
    t, ...state, ...listActions, ...createActions, ...detailActions,
    ...orderActions, ...inspectionActions, ...dispositionActions,
    getStatusType, getStatusLabel: (status: string) => getStatusLabel(status, t),
    formatAmount, RMA_STATUS
  }
}
