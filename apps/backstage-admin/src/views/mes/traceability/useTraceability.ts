import { ElMessage, ElMessageBox } from 'element-plus'
import { computed, ref, onMounted } from 'vue'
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

export function useTraceability() {
const { t } = useI18n()

const activeTab = ref('records')
const listLoading = ref(false)
const chainLoading = ref(false)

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
const chainResult = ref<TraceChain>({ root: null as unknown as TraceRecord, forwardPath: [], backwardPath: [] })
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
  listLoading.value = true
  try {
    const params: { productCode?: string; batchNo?: string; workOrderNo?: string; sn?: string } = {}
    if (listQuery.value.batchNo) params.batchNo = listQuery.value.batchNo
    if (listQuery.value.productCode) params.productCode = listQuery.value.productCode
    if (listQuery.value.sn) params.sn = listQuery.value.sn
    const res = await getTraceRecordListAPI(params)
    recordList.value = res.data || []
  } catch {
    ElMessage.error(t('mes.traceability.loadFailed'))
  } finally {
    listLoading.value = false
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
  } catch {
    ElMessage.error(t('common.submitFailed'))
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
  } catch (error) {
    if (error !== 'cancel') ElMessage.error(t('common.operationFailed'))
  }
}

async function handleForwardTrace(row: TraceRecord) {
  activeTab.value = 'chain'
  chainQuery.value.traceCode = row.traceCode
  await handleForwardChain()
}

async function handleChainQuery() {
  chainError.value = ''
  forwardList.value = []
  backwardList.value = []
  chainResult.value = { root: null as unknown as TraceRecord, forwardPath: [], backwardPath: [] }
  if (!chainQuery.value.traceCode) {
    chainError.value = t('mes.traceability.traceCodeRequired')
    return
  }
  chainLoading.value = true
  try {
    const res = await getTraceChainAPI(chainQuery.value.traceCode)
    chainResult.value = res.data
  } catch {
    chainError.value = t('mes.traceability.traceChainQueryFailed')
  } finally {
    chainLoading.value = false
  }
}

async function handleForwardChain() {
  chainError.value = ''
  forwardList.value = []
  chainResult.value = { root: null as unknown as TraceRecord, forwardPath: [], backwardPath: [] }
  if (!chainQuery.value.traceCode) {
    chainError.value = t('mes.traceability.traceCodeRequired')
    return
  }
  chainLoading.value = true
  try {
    const res = await forwardTraceAPI(chainQuery.value.traceCode)
    forwardList.value = res.data || []
  } catch {
    chainError.value = t('mes.traceability.forwardTraceFailed')
  } finally {
    chainLoading.value = false
  }
}

async function handleBackwardChain() {
  chainError.value = ''
  backwardList.value = []
  chainResult.value = { root: null as unknown as TraceRecord, forwardPath: [], backwardPath: [] }
  if (!chainQuery.value.traceCode) {
    chainError.value = t('mes.traceability.traceCodeRequired')
    return
  }
  chainLoading.value = true
  try {
    const res = await backwardTraceAPI(chainQuery.value.traceCode)
    backwardList.value = res.data || []
  } catch {
    chainError.value = t('mes.traceability.backwardTraceFailed')
  } finally {
    chainLoading.value = false
  }
}

async function handleFullChain() {
  await handleChainQuery()
}

onMounted(() => {
  getList()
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
