import { ElMessage, ElMessageBox } from 'element-plus'
import { computed, ref, onMounted, onBeforeUnmount } from 'vue'
import { useI18n } from 'vue-i18n'
import {
  getTraceRecordListAPI,
  createTraceRecordAPI,
  deleteTraceRecordAPI,
  forwardTraceAPI,
  backwardTraceAPI,
  getTraceChainAPI,
  type TraceRecord,
  type TraceChain,
  type TraceType,
  type TraceSource,
} from '@/apis/traceability-mes'

type TraceChainState = Omit<TraceChain, 'root'> & { root: TraceRecord | null }

export function useTraceability() {
const { t } = useI18n()

const activeTab = ref('records')
const listLoading = ref(false)
const chainLoading = ref(false)
let disposed = false
let listRequestId = 0
let chainRequestId = 0

const listQuery = ref({
  traceCode: '',
  batchNo: '',
  productCode: '',
  sn: '',
})

const recordList = ref<TraceRecord[]>([])
const filteredRecordList = computed(() => {
  const traceCode = listQuery.value.traceCode.trim().toLowerCase()
  return recordList.value.filter(record => !traceCode || record.traceCode.toLowerCase().includes(traceCode))
})

const chainQuery = ref({ traceCode: '' })
const chainResult = ref<TraceChainState>({ root: null, forwardPath: [], backwardPath: [] })
const forwardList = ref<TraceRecord[]>([])
const backwardList = ref<TraceRecord[]>([])
const chainError = ref('')

const createDialogVisible = ref(false)
const createSubmitting = ref(false)
const createForm = ref({
  traceCode: '',
  traceType: 'PRODUCT' as TraceType,
  productCode: '',
  productName: '',
  batchNo: '',
  sn: '',
  source: '' as TraceSource | '',
  workOrderNo: '',
})

const traceTypeOptions = computed(() => [
  { value: 'PRODUCT', label: t('mes.traceability.traceTypePRODUCT') },
  { value: 'BATCH', label: t('mes.traceability.traceTypeBATCH') },
  { value: 'MATERIAL', label: t('mes.traceability.traceTypeMATERIAL') },
  { value: 'SN', label: t('mes.traceability.traceTypeSN') },
  { value: 'WORK_ORDER', label: t('mes.traceability.traceTypeWORK_ORDER') },
  { value: 'PROCESS', label: t('mes.traceability.traceTypePROCESS') },
  { value: 'QC', label: t('mes.traceability.traceTypeQC') },
  { value: 'EQUIPMENT', label: t('mes.traceability.traceTypeEQUIPMENT') },
  { value: 'OPERATOR', label: t('mes.traceability.traceTypeOPERATOR') },
])

const sourceOptions = computed(() => [
  { value: 'WORK_ORDER', label: t('mes.traceability.sourceWORK_ORDER') },
  { value: 'PRODUCTION_TASK', label: t('mes.traceability.sourcePRODUCTION_TASK') },
  { value: 'MATERIAL_ISSUE', label: t('mes.traceability.sourceMATERIAL_ISSUE') },
  { value: 'QC_INSPECTION', label: t('mes.traceability.sourceQC_INSPECTION') },
  { value: 'EQUIPMENT', label: t('mes.traceability.sourceEQUIPMENT') },
  { value: 'ANDON', label: t('mes.traceability.sourceANDON') },
])

function getRelationTagType(rt: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    CONSUMED: 'warning', SPLIT_FROM: 'primary', PARENT: 'info', BIND: 'success',
  }
  return map[rt] || 'info'
}

function formatDateTime(dateStr: string) {
  if (!dateStr) return '-'
  return new Date(dateStr).toLocaleString()
}

async function getList() {
  if (disposed) return
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const params: { productCode?: string; batchNo?: string; workOrderNo?: string; sn?: string } = {}
    if (listQuery.value.batchNo) params.batchNo = listQuery.value.batchNo
    if (listQuery.value.productCode) params.productCode = listQuery.value.productCode
    if (listQuery.value.sn) params.sn = listQuery.value.sn
    const res = await getTraceRecordListAPI(params)
    if (!disposed && requestId === listRequestId) recordList.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) {
      console.error('Failed to load trace records:', error)
      ElMessage.error(t('mes.traceability.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

function handleFilter() {
  getList()
}

function handleCreate() {
  createForm.value = {
    traceCode: '',
    traceType: 'PRODUCT',
    productCode: '',
    productName: '',
    batchNo: '',
    sn: '',
    source: '',
    workOrderNo: '',
  }
  createDialogVisible.value = true
}

function buildCreatePayload() {
  return {
    traceCode: createForm.value.traceCode,
    traceType: createForm.value.traceType,
    productCode: createForm.value.productCode || undefined,
    productName: createForm.value.productName || undefined,
    batchNo: createForm.value.batchNo || undefined,
    sn: createForm.value.sn || undefined,
    source: createForm.value.source || undefined,
    workOrderNo: createForm.value.workOrderNo || undefined,
  }
}

async function submitCreate() {
  if (!createForm.value.traceCode) {
    ElMessage.warning(t('mes.traceability.traceCodeRequired'))
    return
  }
  createSubmitting.value = true
  try {
    await createTraceRecordAPI(buildCreatePayload())
    ElMessage.success(t('mes.traceability.createSuccess'))
    createDialogVisible.value = false
    getList()
  } catch (error: unknown) {
    console.error('Failed to create trace record:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    createSubmitting.value = false
  }
}

async function handleDelete(row: TraceRecord) {
  try {
    await ElMessageBox.confirm(t('mes.traceability.deleteConfirm'), t('common.warning'),
      { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' })
    await deleteTraceRecordAPI(row.id!)
    ElMessage.success(t('mes.traceability.deleteSuccess'))
    getList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete trace record:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

async function handleForwardTrace(row: TraceRecord) {
  activeTab.value = 'chain'
  chainQuery.value.traceCode = row.traceCode
  await handleForwardChain()
}

async function handleChainQuery() {
  const requestId = ++chainRequestId
  chainError.value = ''
  forwardList.value = []
  backwardList.value = []
  chainResult.value = { root: null, forwardPath: [], backwardPath: [] }
  if (!chainQuery.value.traceCode) {
    chainLoading.value = false
    chainError.value = t('mes.traceability.traceCodeRequired')
    return
  }
  chainLoading.value = true
  try {
    const res = await getTraceChainAPI(chainQuery.value.traceCode)
    if (!disposed && requestId === chainRequestId) chainResult.value = res.data
  } catch (error: unknown) {
    if (!disposed && requestId === chainRequestId) {
      console.error('Failed to query trace chain:', error)
      chainError.value = t('mes.traceability.traceChainQueryFailed')
    }
  } finally {
    if (!disposed && requestId === chainRequestId) chainLoading.value = false
  }
}

async function handleForwardChain() {
  const requestId = ++chainRequestId
  chainError.value = ''
  forwardList.value = []
  chainResult.value = { root: null, forwardPath: [], backwardPath: [] }
  if (!chainQuery.value.traceCode) {
    chainLoading.value = false
    chainError.value = t('mes.traceability.traceCodeRequired')
    return
  }
  chainLoading.value = true
  try {
    const res = await forwardTraceAPI(chainQuery.value.traceCode)
    if (!disposed && requestId === chainRequestId) forwardList.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === chainRequestId) {
      console.error('Failed to query forward trace:', error)
      chainError.value = t('mes.traceability.forwardTraceFailed')
    }
  } finally {
    if (!disposed && requestId === chainRequestId) chainLoading.value = false
  }
}

async function handleBackwardChain() {
  const requestId = ++chainRequestId
  chainError.value = ''
  backwardList.value = []
  chainResult.value = { root: null, forwardPath: [], backwardPath: [] }
  if (!chainQuery.value.traceCode) {
    chainLoading.value = false
    chainError.value = t('mes.traceability.traceCodeRequired')
    return
  }
  chainLoading.value = true
  try {
    const res = await backwardTraceAPI(chainQuery.value.traceCode)
    if (!disposed && requestId === chainRequestId) backwardList.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === chainRequestId) {
      console.error('Failed to query backward trace:', error)
      chainError.value = t('mes.traceability.backwardTraceFailed')
    }
  } finally {
    if (!disposed && requestId === chainRequestId) chainLoading.value = false
  }
}

async function handleFullChain() {
  await handleChainQuery()
}

onMounted(() => {
  getList()
})

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  chainRequestId += 1
})

  return {
    activeTab,
    listLoading,
    chainLoading,
    listQuery,
    filteredRecordList,
    chainQuery,
    chainResult,
    forwardList,
    backwardList,
    chainError,
    createDialogVisible,
    createSubmitting,
    createForm,
    traceTypeOptions,
    sourceOptions,
    getRelationTagType,
    formatDateTime,
    getList,
    handleFilter,
    handleCreate,
    submitCreate,
    handleDelete,
    handleForwardTrace,
    handleChainQuery,
    handleForwardChain,
    handleBackwardChain,
    handleFullChain
  }
}
