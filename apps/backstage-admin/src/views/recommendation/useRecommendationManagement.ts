import { ref, onMounted, onBeforeUnmount, reactive, computed, type Ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { FormInstance } from 'element-plus'
import { useI18n } from 'vue-i18n'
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

type Translate = ReturnType<typeof useI18n>['t']
type Disposed = Ref<boolean>

function createRecommendationStatistics() {
  return {
    totalRules: 0,
    activeRules: 0,
    totalRecommendations: 0,
    totalClicks: 0,
    totalConversions: 0,
    avgClickThroughRate: 0,
    avgConversionRate: 0,
    sceneDistribution: {} as Record<string, number>,
    algorithmDistribution: {} as Record<string, number>
  }
}

function createRecommendationQueryState() {
  return reactive<RecommendationRuleQueryParams>({
    pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, ruleName: '', scene: '', status: ''
  })
}

function createRecommendationFormState() {
  return {
    ruleForm: reactive<CreateRecommendationRuleParams>({
      ruleName: '', scene: '', type: 'BOOST', priority: 0, maxItems: 10,
      conditions: '', exclusions: '', boostFactor: 1.0
    }),
    ruleFormRef: ref<FormInstance>(),
    editingId: ref<number | undefined>()
  }
}

function createRecommendationViewState() {
  return {
    loading: ref(false),
    statistics: ref(createRecommendationStatistics()),
    activeTab: ref('rules'),
    ruleList: ref<RecommendationRule[]>([]),
    ruleTotal: ref(0),
    dialogVisible: ref(false),
    dialogTitle: ref('')
  }
}

function createRecommendationSceneOptions(t: Translate) {
  return computed(() => [
    { label: t('recommendationPage.sceneHome'), value: 'HOME' },
    { label: t('recommendationPage.sceneProductDetail'), value: 'PRODUCT_DETAIL' },
    { label: t('recommendationPage.sceneCart'), value: 'CART' },
    { label: t('recommendationPage.sceneSearch'), value: 'SEARCH' },
    { label: t('recommendationPage.sceneCategory'), value: 'CATEGORY' },
    { label: t('recommendationPage.sceneOrderComplete'), value: 'ORDER_COMPLETE' }
  ])
}

function createRecommendationRuleTypeOptions(t: Translate) {
  return computed(() => [
    { label: t('recommendationPage.ruleTypeBoost'), value: 'BOOST' },
    { label: t('recommendationPage.ruleTypeFilter'), value: 'FILTER' },
    { label: t('recommendationPage.ruleTypeRerank'), value: 'RE_RANK' },
    { label: t('recommendationPage.ruleTypeExclude'), value: 'EXCLUDE' },
    { label: t('recommendationPage.ruleTypeCollaborative'), value: 'COLLABORATIVE' },
    { label: t('recommendationPage.ruleTypeContentBased'), value: 'CONTENT_BASED' },
    { label: t('recommendationPage.ruleTypeHybrid'), value: 'HYBRID' },
    { label: t('recommendationPage.ruleTypePopularity'), value: 'POPULARITY' }
  ])
}

function createRecommendationStatusOptions(t: Translate) {
  return computed(() => [
    { label: t('recommendationPage.statusDraft'), value: 'DRAFT' },
    { label: t('recommendationPage.statusActive'), value: 'ACTIVE' },
    { label: t('recommendationPage.statusPaused'), value: 'PAUSED' },
    { label: t('recommendationPage.statusArchived'), value: 'ARCHIVED' }
  ])
}

function createRecommendationState(t: Translate) {
  return {
    ...createRecommendationViewState(),
    query: createRecommendationQueryState(),
    ...createRecommendationFormState(),
    sceneOptions: createRecommendationSceneOptions(t),
    ruleTypeOptions: createRecommendationRuleTypeOptions(t),
    statusOptions: createRecommendationStatusOptions(t)
  }
}

type RecommendationState = ReturnType<typeof createRecommendationState>

async function loadRecommendationStatistics(state: RecommendationState, requestId: number, currentRequestId: () => number, disposed: Disposed, t: Translate) {
  try {
    const response = await getRecommendationStatisticsAPI()
    if (!disposed.value && requestId === currentRequestId()) state.statistics.value = response.data
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load recommendation statistics:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

async function loadRecommendationRules(state: RecommendationState, requestId: number, currentRequestId: () => number, disposed: Disposed, t: Translate) {
  if (disposed.value) return
  state.loading.value = true
  try {
    const response = await getRecommendationRuleListAPI({ ...state.query })
    if (!disposed.value && requestId === currentRequestId()) {
      state.ruleList.value = response.data.list
      state.ruleTotal.value = response.data.total
    }
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load recommendation rules:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed.value && requestId === currentRequestId()) state.loading.value = false
  }
}

function useRecommendationLoaders(state: RecommendationState, disposed: Disposed, t: Translate) {
  let statisticsRequestId = 0
  let ruleListRequestId = 0
  const getStatistics = () => loadRecommendationStatistics(state, ++statisticsRequestId, () => statisticsRequestId, disposed, t)
  const getRuleList = () => loadRecommendationRules(state, ++ruleListRequestId, () => ruleListRequestId, disposed, t)
  return { getStatistics, getRuleList }
}

type RecommendationLoaders = ReturnType<typeof useRecommendationLoaders>

function createRecommendationListActions(state: RecommendationState, loaders: RecommendationLoaders) {
  const handleSearch = () => {
    state.query.pageNum = 1
    void loaders.getRuleList()
  }
  const handleReset = () => {
    Object.assign(state.query, { pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, ruleName: '', scene: '', status: '' })
    void loaders.getRuleList()
  }
  return { handleSearch, handleReset }
}

function createRecommendationDisplayActions(state: RecommendationState) {
  const getStatusTagType = (status: string): 'success' | 'warning' | 'danger' | 'info' | 'primary' => {
    const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = {
      DRAFT: 'info', ACTIVE: 'success', PAUSED: 'warning', ARCHIVED: 'danger'
    }
    return map[status] || 'info'
  }
  const getTypeTagType = (type: string): 'success' | 'warning' | 'danger' | 'info' | 'primary' => {
    const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = {
      BOOST: 'success', FILTER: 'warning', RE_RANK: 'primary', EXCLUDE: 'danger',
      COLLABORATIVE: 'primary', CONTENT_BASED: 'success', HYBRID: 'warning', POPULARITY: 'info'
    }
    return map[type] || 'info'
  }
  const getSceneLabel = (scene: string) => state.sceneOptions.value.find(item => item.value === scene)?.label ?? scene
  const getTypeLabel = (type: string) => state.ruleTypeOptions.value.find(item => item.value === type)?.label ?? type
  const getStatusLabel = (status: string) => state.statusOptions.value.find(item => item.value === status)?.label ?? status
  return { getStatusTagType, getTypeTagType, getSceneLabel, getTypeLabel, getStatusLabel }
}

function resetRecommendationRuleForm(state: RecommendationState) {
  Object.assign(state.ruleForm, {
    ruleName: '', scene: '', type: 'BOOST', priority: 0, maxItems: 10,
    conditions: '', exclusions: '', boostFactor: 1.0
  })
}

function openRecommendationAddDialog(state: RecommendationState, t: Translate) {
  state.dialogTitle.value = t('common.add')
  state.editingId.value = undefined
  resetRecommendationRuleForm(state)
  state.dialogVisible.value = true
}

function openRecommendationEditDialog(state: RecommendationState, row: RecommendationRule, t: Translate) {
  state.dialogTitle.value = t('common.edit')
  state.editingId.value = row.id
  Object.assign(state.ruleForm, {
    ruleName: row.ruleName, scene: row.scene, type: row.type, priority: row.priority,
    maxItems: row.maxItems, conditions: row.conditions || '', exclusions: row.exclusions || '',
    boostFactor: row.boostFactor ? Number(row.boostFactor) : 1.0
  })
  state.dialogVisible.value = true
}

async function submitRecommendationRule(state: RecommendationState, loaders: RecommendationLoaders, t: Translate) {
  try {
    if (state.editingId.value) {
      await updateRecommendationRuleAPI(state.editingId.value, state.ruleForm)
      ElMessage.success(t('common.updateSuccess'))
    } else {
      await createRecommendationRuleAPI(state.ruleForm)
      ElMessage.success(t('common.createSuccess'))
    }
    state.dialogVisible.value = false
    await Promise.all([loaders.getRuleList(), loaders.getStatistics()])
  } catch (error: unknown) {
    console.error('Recommendation rule operation failed:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

function createRecommendationDialogActions(state: RecommendationState, loaders: RecommendationLoaders, t: Translate) {
  return {
    handleAdd: () => openRecommendationAddDialog(state, t),
    handleEdit: (row: RecommendationRule) => openRecommendationEditDialog(state, row, t),
    handleSubmit: () => submitRecommendationRule(state, loaders, t)
  }
}

async function runRecommendationRuleAction(row: RecommendationRule, action: (id: number) => Promise<unknown>, successKey: string, getRuleList: () => Promise<void>, getStatistics: () => Promise<void>, t: Translate, confirm = false) {
  if (!row.id) return
  try {
    if (confirm) await ElMessageBox.confirm(t('recommendationPage.deleteConfirm'), t('common.warning'), { type: 'warning' })
    await action(row.id)
    ElMessage.success(t(successKey))
    await Promise.all([getRuleList(), getStatistics()])
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Recommendation rule operation failed:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

function createRecommendationMutationActions(loaders: RecommendationLoaders, t: Translate) {
  const handleDelete = (row: RecommendationRule) => runRecommendationRuleAction(row, deleteRecommendationRuleAPI, 'common.deleteSuccess', loaders.getRuleList, loaders.getStatistics, t, true)
  const handleActivate = (row: RecommendationRule) => runRecommendationRuleAction(row, activateRecommendationRuleAPI, 'message.operationSuccess', loaders.getRuleList, loaders.getStatistics, t)
  const handlePause = (row: RecommendationRule) => runRecommendationRuleAction(row, pauseRecommendationRuleAPI, 'message.operationSuccess', loaders.getRuleList, loaders.getStatistics, t)
  return { handleDelete, handleActivate, handlePause }
}

export const useRecommendationManagement = () => {
  const { t } = useI18n()
  const disposed = ref(false)
  const state = createRecommendationState(t)
  const loaders = useRecommendationLoaders(state, disposed, t)
  const listActions = createRecommendationListActions(state, loaders)
  const displayActions = createRecommendationDisplayActions(state)
  const dialogActions = createRecommendationDialogActions(state, loaders, t)
  const mutationActions = createRecommendationMutationActions(loaders, t)
  onMounted(() => {
    void loaders.getStatistics()
    void loaders.getRuleList()
  })
  onBeforeUnmount(() => { disposed.value = true })
  return { ...state, ...loaders, ...listActions, ...displayActions, ...dialogActions, ...mutationActions }
}
