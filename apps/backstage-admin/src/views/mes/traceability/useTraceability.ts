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
type Translate = (key: string) => string

function createEmptyTraceForm() {
  return {
    traceCode: '',
    traceType: 'PRODUCT' as TraceType,
    productCode: '',
    productName: '',
    batchNo: '',
    sn: '',
    source: '' as TraceSource | '',
    workOrderNo: '',
  }
}

class TraceabilityController {
  private t: Translate
  private disposed = false
  private listRequestId = 0
  private chainRequestId = 0

  activeTab = ref('records')
  listLoading = ref(false)
  chainLoading = ref(false)
  listQuery = ref({ traceCode: '', batchNo: '', productCode: '', sn: '' })
  recordList = ref<TraceRecord[]>([])
  filteredRecordList = computed(() => {
    const traceCode = this.listQuery.value.traceCode.trim().toLowerCase()
    return this.recordList.value.filter(record => !traceCode || record.traceCode.toLowerCase().includes(traceCode))
  })
  chainQuery = ref({ traceCode: '' })
  chainResult = ref<TraceChainState>({ root: null, forwardPath: [], backwardPath: [] })
  forwardList = ref<TraceRecord[]>([])
  backwardList = ref<TraceRecord[]>([])
  chainError = ref('')
  createDialogVisible = ref(false)
  createSubmitting = ref(false)
  createForm = ref(createEmptyTraceForm())
  traceTypeOptions = computed(() => [
    { value: 'PRODUCT', label: this.t('mes.traceability.traceTypePRODUCT') },
    { value: 'BATCH', label: this.t('mes.traceability.traceTypeBATCH') },
    { value: 'MATERIAL', label: this.t('mes.traceability.traceTypeMATERIAL') },
    { value: 'SN', label: this.t('mes.traceability.traceTypeSN') },
    { value: 'WORK_ORDER', label: this.t('mes.traceability.traceTypeWORK_ORDER') },
    { value: 'PROCESS', label: this.t('mes.traceability.traceTypePROCESS') },
    { value: 'QC', label: this.t('mes.traceability.traceTypeQC') },
    { value: 'EQUIPMENT', label: this.t('mes.traceability.traceTypeEQUIPMENT') },
    { value: 'OPERATOR', label: this.t('mes.traceability.traceTypeOPERATOR') },
  ])
  sourceOptions = computed(() => [
    { value: 'WORK_ORDER', label: this.t('mes.traceability.sourceWORK_ORDER') },
    { value: 'PRODUCTION_TASK', label: this.t('mes.traceability.sourcePRODUCTION_TASK') },
    { value: 'MATERIAL_ISSUE', label: this.t('mes.traceability.sourceMATERIAL_ISSUE') },
    { value: 'QC_INSPECTION', label: this.t('mes.traceability.sourceQC_INSPECTION') },
    { value: 'EQUIPMENT', label: this.t('mes.traceability.sourceEQUIPMENT') },
    { value: 'ANDON', label: this.t('mes.traceability.sourceANDON') },
  ])

  constructor(t: Translate) {
    this.t = t
  }

  getRelationTagType(rt: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
    const map: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
      CONSUMED: 'warning', SPLIT_FROM: 'primary', PARENT: 'info', BIND: 'success',
    }
    return map[rt] || 'info'
  }

  formatDateTime(dateStr: string) {
    if (!dateStr) return '-'
    return new Date(dateStr).toLocaleString()
  }

  buildListParams() {
    const params: { productCode?: string; batchNo?: string; workOrderNo?: string; sn?: string } = {}
    if (this.listQuery.value.batchNo) params.batchNo = this.listQuery.value.batchNo
    if (this.listQuery.value.productCode) params.productCode = this.listQuery.value.productCode
    if (this.listQuery.value.sn) params.sn = this.listQuery.value.sn
    return params
  }

  async getList() {
    if (this.disposed) return
    const requestId = ++this.listRequestId
    const isCurrent = () => !this.disposed && requestId === this.listRequestId
    this.listLoading.value = true
    try {
      const res = await getTraceRecordListAPI(this.buildListParams())
      if (isCurrent()) this.recordList.value = res.data || []
    } catch (error: unknown) {
      if (isCurrent()) {
        console.error('Failed to load trace records:', error)
        ElMessage.error(this.t('mes.traceability.loadFailed'))
      }
    } finally {
      if (isCurrent()) this.listLoading.value = false
    }
  }

  handleFilter() {
    this.getList()
  }

  handleCreate() {
    this.createForm.value = createEmptyTraceForm()
    this.createDialogVisible.value = true
  }

  buildCreatePayload() {
    return {
      traceCode: this.createForm.value.traceCode,
      traceType: this.createForm.value.traceType,
      productCode: this.createForm.value.productCode || undefined,
      productName: this.createForm.value.productName || undefined,
      batchNo: this.createForm.value.batchNo || undefined,
      sn: this.createForm.value.sn || undefined,
      source: this.createForm.value.source || undefined,
      workOrderNo: this.createForm.value.workOrderNo || undefined,
    }
  }

  async submitCreate() {
    if (!this.createForm.value.traceCode) {
      ElMessage.warning(this.t('mes.traceability.traceCodeRequired'))
      return
    }
    this.createSubmitting.value = true
    try {
      await createTraceRecordAPI(this.buildCreatePayload())
      ElMessage.success(this.t('mes.traceability.createSuccess'))
      this.createDialogVisible.value = false
      this.getList()
    } catch (error: unknown) {
      console.error('Failed to create trace record:', error)
      ElMessage.error(this.t('message.operationFailed'))
    } finally {
      this.createSubmitting.value = false
    }
  }

  async handleDelete(row: TraceRecord) {
    try {
      await ElMessageBox.confirm(this.t('mes.traceability.deleteConfirm'), this.t('common.warning'),
        { confirmButtonText: this.t('common.confirm'), cancelButtonText: this.t('common.cancel'), type: 'warning' })
      await deleteTraceRecordAPI(row.id!)
      ElMessage.success(this.t('mes.traceability.deleteSuccess'))
      this.getList()
    } catch (error: unknown) {
      if (error !== 'cancel' && error !== 'close') {
        console.error('Failed to delete trace record:', error)
        ElMessage.error(this.t('message.operationFailed'))
      }
    }
  }

  async handleForwardTrace(row: TraceRecord) {
    this.activeTab.value = 'chain'
    this.chainQuery.value.traceCode = row.traceCode
    await this.handleForwardChain()
  }

  prepareChainRequest() {
    this.chainRequestId += 1
    this.chainError.value = ''
    if (this.chainQuery.value.traceCode) {
      this.chainLoading.value = true
      return true
    }
    this.chainLoading.value = false
    this.chainError.value = this.t('mes.traceability.traceCodeRequired')
    return false
  }

  async requestChain<T>(
    request: () => Promise<{ data: T }>,
    apply: (data: T) => void,
    errorContext: string,
    errorKey: string
  ) {
    const requestId = this.chainRequestId
    try {
      const res = await request()
      if (!this.disposed && requestId === this.chainRequestId) apply(res.data)
    } catch (error: unknown) {
      if (!this.disposed && requestId === this.chainRequestId) {
        console.error(errorContext, error)
        this.chainError.value = this.t(errorKey)
      }
    } finally {
      if (!this.disposed && requestId === this.chainRequestId) this.chainLoading.value = false
    }
  }

  async handleChainQuery() {
    this.forwardList.value = []
    this.backwardList.value = []
    this.chainResult.value = { root: null, forwardPath: [], backwardPath: [] }
    if (!this.prepareChainRequest()) return
    const request = () => getTraceChainAPI(this.chainQuery.value.traceCode)
    await this.requestChain(request, data => { this.chainResult.value = data }, 'Failed to query trace chain:', 'mes.traceability.traceChainQueryFailed')
  }

  async handleForwardChain() {
    this.forwardList.value = []
    this.chainResult.value = { root: null, forwardPath: [], backwardPath: [] }
    if (!this.prepareChainRequest()) return
    const request = () => forwardTraceAPI(this.chainQuery.value.traceCode)
    await this.requestChain(request, data => { this.forwardList.value = data || [] }, 'Failed to query forward trace:', 'mes.traceability.forwardTraceFailed')
  }

  async handleBackwardChain() {
    this.backwardList.value = []
    this.chainResult.value = { root: null, forwardPath: [], backwardPath: [] }
    if (!this.prepareChainRequest()) return
    const request = () => backwardTraceAPI(this.chainQuery.value.traceCode)
    await this.requestChain(request, data => { this.backwardList.value = data || [] }, 'Failed to query backward trace:', 'mes.traceability.backwardTraceFailed')
  }

  async handleFullChain() {
    await this.handleChainQuery()
  }

  registerLifecycle() {
    onMounted(() => { this.getList() })
    onBeforeUnmount(() => {
      this.disposed = true
      this.listRequestId += 1
      this.chainRequestId += 1
    })
  }

  exposeState() {
    return {
      activeTab: this.activeTab,
      listLoading: this.listLoading,
      chainLoading: this.chainLoading,
      listQuery: this.listQuery,
      filteredRecordList: this.filteredRecordList,
      chainQuery: this.chainQuery,
      chainResult: this.chainResult,
      forwardList: this.forwardList,
      backwardList: this.backwardList,
      chainError: this.chainError,
      createDialogVisible: this.createDialogVisible,
      createSubmitting: this.createSubmitting,
      createForm: this.createForm,
      traceTypeOptions: this.traceTypeOptions,
      sourceOptions: this.sourceOptions,
    }
  }

  exposeActions() {
    return {
      getRelationTagType: (rt: string) => this.getRelationTagType(rt),
      formatDateTime: (dateStr: string) => this.formatDateTime(dateStr),
      getList: () => this.getList(),
      handleFilter: () => this.handleFilter(),
      handleCreate: () => this.handleCreate(),
      submitCreate: () => this.submitCreate(),
      handleDelete: (row: TraceRecord) => this.handleDelete(row),
      handleForwardTrace: (row: TraceRecord) => this.handleForwardTrace(row),
      handleChainQuery: () => this.handleChainQuery(),
      handleForwardChain: () => this.handleForwardChain(),
      handleBackwardChain: () => this.handleBackwardChain(),
      handleFullChain: () => this.handleFullChain(),
    }
  }
}

export function useTraceability() {
  const { t } = useI18n()
  const controller = new TraceabilityController(key => t(key))
  controller.registerLifecycle()
  return { ...controller.exposeState(), ...controller.exposeActions() }
}
