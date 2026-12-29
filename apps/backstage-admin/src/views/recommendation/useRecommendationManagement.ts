import { ref, onMounted, onBeforeUnmount, reactive, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { FormInstance } from 'element-plus'
import {
  getRecommendationRuleListAPI,
  getRecommendationStatisticsAPI,
  createRecommendationRuleAPI,
  updateRecommendationRuleAPI,
  deleteRecommendationRuleAPI,
  activateRecommendationRuleAPI,
  pauseRecommendationRuleAPI,
  type RecommendationRule,
  type RecommendationRuleQueryParams,
  type CreateRecommendationRuleParams
} from '@/apis/recommendation'
import { DEFAULT_PAGE_SIZE } from '@/constants'
import { t } from '@/locales'

export const useRecommendationManagement = () => {
const loading = ref(false)
let disposed = false
let statisticsRequestId = 0
let ruleListRequestId = 0
const statistics = ref({
  totalRules: 0,
  activeRules: 0,
  totalRecommendations: 0,
  totalClicks: 0,
  totalConversions: 0,
  avgClickThroughRate: 0,
  avgConversionRate: 0,
  sceneDistribution: {} as Record<string, number>,
  algorithmDistribution: {} as Record<string, number>
})
const activeTab = ref('rules')


const query = reactive<RecommendationRuleQueryParams>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  ruleName: '',
  scene: '',
  status: ''
})

const ruleList = ref<RecommendationRule[]>([])
const ruleTotal = ref(0)


const dialogVisible = ref(false)
const dialogTitle = ref('')
const ruleForm = reactive<CreateRecommendationRuleParams>({
  ruleName: '',
  scene: '',
  type: 'BOOST',
  priority: 0,
  maxItems: 10,
  conditions: '',
  exclusions: '',
  boostFactor: 1.0
})
const ruleFormRef = ref<FormInstance>()
const editingId = ref<number | undefined>()

const sceneOptions = computed(() => [
  { label: t('recommendationPage.sceneHome'), value: 'HOME' },
  { label: t('recommendationPage.sceneProductDetail'), value: 'PRODUCT_DETAIL' },
  { label: t('recommendationPage.sceneCart'), value: 'CART' },
  { label: t('recommendationPage.sceneSearch'), value: 'SEARCH' },
  { label: t('recommendationPage.sceneCategory'), value: 'CATEGORY' },
  { label: t('recommendationPage.sceneOrderComplete'), value: 'ORDER_COMPLETE' }
])

const ruleTypeOptions = computed(() => [
  { label: t('recommendationPage.ruleTypeBoost'), value: 'BOOST' },
  { label: t('recommendationPage.ruleTypeFilter'), value: 'FILTER' },
  { label: t('recommendationPage.ruleTypeRerank'), value: 'RE_RANK' },
  { label: t('recommendationPage.ruleTypeExclude'), value: 'EXCLUDE' },
  { label: t('recommendationPage.ruleTypeCollaborative'), value: 'COLLABORATIVE' },
  { label: t('recommendationPage.ruleTypeContentBased'), value: 'CONTENT_BASED' },
  { label: t('recommendationPage.ruleTypeHybrid'), value: 'HYBRID' },
  { label: t('recommendationPage.ruleTypePopularity'), value: 'POPULARITY' }
])

const statusOptions = computed(() => [
  { label: t('recommendationPage.statusDraft'), value: 'DRAFT' },
  { label: t('recommendationPage.statusActive'), value: 'ACTIVE' },
  { label: t('recommendationPage.statusPaused'), value: 'PAUSED' },
  { label: t('recommendationPage.statusArchived'), value: 'ARCHIVED' }
])

const getStatusTagType = (status: string): 'success' | 'warning' | 'danger' | 'info' | 'primary' => {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = {
    DRAFT: 'info',
    ACTIVE: 'success',
    PAUSED: 'warning',
    ARCHIVED: 'danger'
  }
  return map[status] || 'info'
}

const getTypeTagType = (type: string): 'success' | 'warning' | 'danger' | 'info' | 'primary' => {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = {
    BOOST: 'success',
    FILTER: 'warning',
    RE_RANK: 'primary',
    EXCLUDE: 'danger',
    COLLABORATIVE: 'primary',
    CONTENT_BASED: 'success',
    HYBRID: 'warning',
    POPULARITY: 'info'
  }
  return map[type] || 'info'
}

const getSceneLabel = (scene: string) => sceneOptions.value.find(item => item.value === scene)?.label ?? scene
const getTypeLabel = (type: string) => ruleTypeOptions.value.find(item => item.value === type)?.label ?? type
const getStatusLabel = (status: string) => statusOptions.value.find(item => item.value === status)?.label ?? status


const getStatistics = async () => {
  if (disposed) return
  const requestId = ++statisticsRequestId
  try {
    const res = await getRecommendationStatisticsAPI()
    if (!disposed && requestId === statisticsRequestId) statistics.value = res.data
  } catch (error: unknown) {
    if (!disposed && requestId === statisticsRequestId) {
      console.error('Failed to load recommendation statistics:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

const getRuleList = async () => {
  if (disposed) return
  const requestId = ++ruleListRequestId
  const params = { ...query }
  loading.value = true
  try {
    const res = await getRecommendationRuleListAPI(params)
    if (!disposed && requestId === ruleListRequestId) {
      ruleList.value = res.data.list
      ruleTotal.value = res.data.total
    }
  } catch (error: unknown) {
    if (!disposed && requestId === ruleListRequestId) {
      console.error('Failed to load recommendation rules:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed && requestId === ruleListRequestId) loading.value = false
  }
}

const handleSearch = () => {
  query.pageNum = 1
  getRuleList()
}

const handleReset = () => {
  Object.assign(query, {
    pageNum: 1,
    pageSize: DEFAULT_PAGE_SIZE,
    ruleName: '',
    scene: '',
    status: ''
  })
  getRuleList()
}

const handleAdd = () => {
  dialogTitle.value = t('common.add')
  editingId.value = undefined
  Object.assign(ruleForm, {
    ruleName: '',
    scene: '',
    type: 'BOOST',
    priority: 0,
    maxItems: 10,
    conditions: '',
    exclusions: '',
    boostFactor: 1.0
  })
  dialogVisible.value = true
}

const handleEdit = (row: RecommendationRule) => {
  dialogTitle.value = t('common.edit')
  editingId.value = row.id
  Object.assign(ruleForm, {
    ruleName: row.ruleName,
    scene: row.scene,
    type: row.type,
    priority: row.priority,
    maxItems: row.maxItems,
    conditions: row.conditions || '',
    exclusions: row.exclusions || '',
    boostFactor: row.boostFactor ? Number(row.boostFactor) : 1.0
  })
  dialogVisible.value = true
}

const handleDelete = async (row: RecommendationRule) => {
  if (!row.id) return
  try {
    await ElMessageBox.confirm(t('recommendationPage.deleteConfirm'), t('common.warning'), {
      type: 'warning'
    })
    await deleteRecommendationRuleAPI(row.id)
    ElMessage.success(t('common.deleteSuccess'))
    getRuleList()
    getStatistics()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete recommendation rule:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

const handleActivate = async (row: RecommendationRule) => {
  const id = row.id
  if (!id) return
  try {
    await activateRecommendationRuleAPI(id)
    ElMessage.success(t('message.operationSuccess'))
    getRuleList()
    getStatistics()
  } catch (error: unknown) {
    console.error('Recommendation rule operation failed:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const handlePause = async (row: RecommendationRule) => {
  const id = row.id
  if (!id) return
  try {
    await pauseRecommendationRuleAPI(id)
    ElMessage.success(t('message.operationSuccess'))
    getRuleList()
    getStatistics()
  } catch (error: unknown) {
    console.error('Recommendation rule operation failed:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const handleSubmit = async () => {
  try {
    if (editingId.value) {
      await updateRecommendationRuleAPI(editingId.value, ruleForm)
      ElMessage.success(t('common.updateSuccess'))
    } else {
      await createRecommendationRuleAPI(ruleForm)
      ElMessage.success(t('common.createSuccess'))
    }
    dialogVisible.value = false
    getRuleList()
    getStatistics()
  } catch (error: unknown) {
    console.error('Recommendation rule operation failed:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

onMounted(() => {
  getStatistics()
  getRuleList()
})

onBeforeUnmount(() => {
  disposed = true
  statisticsRequestId += 1
  ruleListRequestId += 1
})

  return {
    loading,
    statistics,
    activeTab,
    query,
    ruleList,
    ruleTotal,
    dialogVisible,
    dialogTitle,
    ruleForm,
    ruleFormRef,
    editingId,
    sceneOptions,
    ruleTypeOptions,
    statusOptions,
    getStatusTagType,
    getTypeTagType,
    getSceneLabel,
    getTypeLabel,
    getStatusLabel,
    getStatistics,
    getRuleList,
    handleSearch,
    handleReset,
    handleAdd,
    handleEdit,
    handleDelete,
    handleActivate,
    handlePause,
    handleSubmit
  }
}
