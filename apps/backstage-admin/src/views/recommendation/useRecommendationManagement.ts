import { ref, onMounted, reactive } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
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
import { MESSAGE_DURATION_SHORT, DEFAULT_PAGE_SIZE } from '@/constants'
import { t } from '@/locales'

export const useRecommendationManagement = () => {
const loading = ref(false)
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
const ruleFormRef = ref()
const editingId = ref<number | undefined>()

const sceneOptions = [
  { label: 'Home', value: 'HOME' },
  { label: 'Product Detail', value: 'PRODUCT_DETAIL' },
  { label: 'Cart', value: 'CART' },
  { label: 'Search', value: 'SEARCH' },
  { label: 'Category', value: 'CATEGORY' },
  { label: 'Order Complete', value: 'ORDER_COMPLETE' }
]

const ruleTypeOptions = [
  { label: 'BOOST', value: 'BOOST' },
  { label: 'FILTER', value: 'FILTER' },
  { label: 'RE_RANK', value: 'RE_RANK' },
  { label: 'EXCLUDE', value: 'EXCLUDE' },
  { label: 'COLLABORATIVE', value: 'COLLABORATIVE' },
  { label: 'CONTENT_BASED', value: 'CONTENT_BASED' },
  { label: 'HYBRID', value: 'HYBRID' },
  { label: 'POPULARITY', value: 'POPULARITY' }
]

const statusOptions = [
  { label: 'DRAFT', value: 'DRAFT' },
  { label: 'ACTIVE', value: 'ACTIVE' },
  { label: 'PAUSED', value: 'PAUSED' },
  { label: 'ARCHIVED', value: 'ARCHIVED' }
]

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


const getStatistics = async () => {
  try {
    const res = await getRecommendationStatisticsAPI()
    statistics.value = res.data
  } catch {
    ElMessage.error(t('common.queryFailed'))
  }
}

const getRuleList = async () => {
  loading.value = true
  try {
    const res = await getRecommendationRuleListAPI(query)
    ruleList.value = res.data.list
    ruleTotal.value = res.data.total
  } catch {
    ElMessage.error(t('common.queryFailed'))
  } finally {
    loading.value = false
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
    boostFactor: '1.0'
  })
  dialogVisible.value = true
}

const handleEdit = (row: RecommendationRule) => {
  dialogTitle.value = t('common.edit')
  editingId.value = row.id
  Object.assign(ruleForm, {
    ruleName: row.ruleName,
    scene: row.scene,
    type: row.type as string,
    priority: row.priority,
    maxItems: row.maxItems,
    conditions: row.conditions || '',
    exclusions: row.exclusions || '',
    boostFactor: row.boostFactor ? Number(row.boostFactor) : 1.0
  })
  dialogVisible.value = true
}

const handleDelete = async (row: RecommendationRule) => {
  try {
    await ElMessageBox.confirm('Delete this rule?', t('common.warning'), {
      type: 'warning'
    })
    await deleteRecommendationRuleAPI(row.id!)
    ElMessage.success(t('common.deleteSuccess'))
    getRuleList()
    getStatistics()
  } catch {
    
  }
}

const handleActivate = async (row: RecommendationRule) => {
  try {
    await activateRecommendationRuleAPI(row.id!)
    ElMessage.success(t('common.operationSuccess'))
    getRuleList()
    getStatistics()
  } catch {
    ElMessage.error(t('common.operationFailed'))
  }
}

const handlePause = async (row: RecommendationRule) => {
  try {
    await pauseRecommendationRuleAPI(row.id!)
    ElMessage.success(t('common.operationSuccess'))
    getRuleList()
    getStatistics()
  } catch {
    ElMessage.error(t('common.operationFailed'))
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
  } catch {
    ElMessage.error(t('common.operationFailed'))
  }
}

onMounted(() => {
  getStatistics()
  getRuleList()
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
