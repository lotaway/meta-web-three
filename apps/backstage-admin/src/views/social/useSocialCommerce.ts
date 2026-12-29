import { computed, onBeforeUnmount, onMounted, ref, type Ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage } from 'element-plus'
import {
  getGroupBuyActivityListAPI,
  getShareRewardConfigListAPI,
  getDistributionRelationListAPI,
  getCommunityListAPI,
  getGroupBuyOrderListAPI,
  createGroupBuyActivityAPI,
  createShareRewardConfigAPI,
  createCommunityAPI,
  type GroupBuyActivity,
  type ShareRewardConfig,
  type DistributionRelation,
  type Community,
  type GroupBuyOrder
} from '@/apis/social'

type ListKey = 'groupBuy' | 'share' | 'distribution' | 'community' | 'order'
type DialogType = 'groupBuy' | 'share' | 'community'
type Translate = ReturnType<typeof useI18n>['t']
type DisposedRef = Ref<boolean>
type SocialCreateHandlers = Record<DialogType, () => Promise<unknown>>

function useSocialListState() {
  return {
    activeTab: ref<ListKey>('groupBuy'),
    groupBuyLoading: ref(false),
    groupBuyList: ref<GroupBuyActivity[]>([]),
    shareLoading: ref(false),
    shareList: ref<ShareRewardConfig[]>([]),
    distributionLoading: ref(false),
    distributionList: ref<DistributionRelation[]>([]),
    communityLoading: ref(false),
    communityList: ref<Community[]>([]),
    orderLoading: ref(false),
    orderList: ref<GroupBuyOrder[]>([])
  }
}

function useSocialFormState() {
  const groupBuyFormData = ref({
    activityName: '', productId: 0, groupPrice: 0, originalPrice: 0,
    requiredCount: 2, startTime: '', endTime: ''
  })
  const shareFormData = ref({
    name: '', rewardType: 1, fixedAmount: 0, percentage: 0,
    maxRewardCount: 0, maxRewardAmount: 0, validFrom: '', validTo: ''
  })
  const communityFormData = ref({
    name: '', description: '', ownerId: 0, avatarUrl: '', maxMembers: 100
  })
  return { groupBuyFormData, shareFormData, communityFormData }
}

function useSocialDialogState(t: Translate) {
  const dialogVisible = ref(false)
  const dialogLoading = ref(false)
  const dialogType = ref<DialogType>('groupBuy')
  const dialogTitle = computed(() => {
    const labels = {
      groupBuy: t('socialCommerce.groupBuy'),
      share: t('socialCommerce.shareRewards'),
      community: t('socialCommerce.community')
    }
    return t('socialCommerce.addTitle', { type: labels[dialogType.value] })
  })
  return { dialogVisible, dialogLoading, dialogType, dialogTitle }
}

function useSocialCommerceState(t: Translate) {
  return { ...useSocialListState(), ...useSocialFormState(), ...useSocialDialogState(t) }
}

type SocialCommerceState = ReturnType<typeof useSocialCommerceState>

async function runListRequest<T>(key: ListKey, requestId: number, requestIds: Record<ListKey, number>, disposed: DisposedRef, request: () => Promise<{ data: { data?: T[] } }>, update: (items: T[]) => void, setLoading: (value: boolean) => void, label: string, t: Translate) {
  setLoading(true)
  try {
    const response = await request()
    if (!disposed.value && requestId === requestIds[key]) update(response.data?.data ?? [])
  } catch (error: unknown) {
    if (!disposed.value && requestId === requestIds[key]) {
      console.error(`Failed to load social commerce ${key}:`, error)
      ElMessage.error(t('socialCommerce.loadFailed', { resource: label }))
    }
  } finally {
    if (!disposed.value && requestId === requestIds[key]) setLoading(false)
  }
}

function createSocialListLoader<T>(key: ListKey, requestIds: Record<ListKey, number>, disposed: DisposedRef, request: () => Promise<{ data: { data?: T[] } }>, update: (items: T[]) => void, setLoading: (value: boolean) => void, label: string, t: Translate) {
  return () => runListRequest(key, ++requestIds[key], requestIds, disposed, request, update, setLoading, label, t)
}

function useSocialCommerceLoaders(state: SocialCommerceState, disposed: DisposedRef, t: Translate) {
  const requestIds: Record<ListKey, number> = { groupBuy: 0, share: 0, distribution: 0, community: 0, order: 0 }
  const getGroupBuyList = createSocialListLoader('groupBuy', requestIds, disposed, () => getGroupBuyActivityListAPI({ pageNum: 1, pageSize: 10 }), items => { state.groupBuyList.value = items }, value => { state.groupBuyLoading.value = value }, t('socialCommerce.groupBuy'), t)
  const getShareList = createSocialListLoader('share', requestIds, disposed, () => getShareRewardConfigListAPI({ pageNum: 1, pageSize: 10 }), items => { state.shareList.value = items }, value => { state.shareLoading.value = value }, t('socialCommerce.shareRewards'), t)
  const getDistributionList = createSocialListLoader('distribution', requestIds, disposed, () => getDistributionRelationListAPI({ pageNum: 1, pageSize: 10 }), items => { state.distributionList.value = items }, value => { state.distributionLoading.value = value }, t('socialCommerce.distribution'), t)
  const getCommunityList = createSocialListLoader('community', requestIds, disposed, () => getCommunityListAPI({ pageNum: 1, pageSize: 10 }), items => { state.communityList.value = items }, value => { state.communityLoading.value = value }, t('socialCommerce.community'), t)
  const getOrderList = createSocialListLoader('order', requestIds, disposed, () => getGroupBuyOrderListAPI({ pageNum: 1, pageSize: 10 }), items => { state.orderList.value = items }, value => { state.orderLoading.value = value }, t('socialCommerce.orders'), t)
  return { requestIds, getGroupBuyList, getShareList, getDistributionList, getCommunityList, getOrderList }
}

function useSocialTabActions(state: SocialCommerceState, loaders: ReturnType<typeof useSocialCommerceLoaders>) {
  const tabLoaders: Record<ListKey, () => Promise<void>> = {
    groupBuy: loaders.getGroupBuyList, share: loaders.getShareList,
    distribution: loaders.getDistributionList, community: loaders.getCommunityList, order: loaders.getOrderList
  }
  const handleTabChange = (tab: string) => {
    if (!(tab in tabLoaders)) return
    state.activeTab.value = tab as ListKey
    void tabLoaders[state.activeTab.value]()
  }
  return { handleTabChange, tabLoaders }
}

function resetGroupBuyForm(state: SocialCommerceState) {
  state.groupBuyFormData.value = {
    activityName: '', productId: 0, groupPrice: 0, originalPrice: 0,
    requiredCount: 2, startTime: '', endTime: ''
  }
}

function resetShareForm(state: SocialCommerceState) {
  state.shareFormData.value = {
    name: '', rewardType: 1, fixedAmount: 0, percentage: 0,
    maxRewardCount: 0, maxRewardAmount: 0, validFrom: '', validTo: ''
  }
}

function resetCommunityForm(state: SocialCommerceState) {
  state.communityFormData.value = { name: '', description: '', ownerId: 0, avatarUrl: '', maxMembers: 100 }
}

function resetSocialForms(state: SocialCommerceState) {
  resetGroupBuyForm(state)
  resetShareForm(state)
  resetCommunityForm(state)
}

function validateGroupBuyForm(state: SocialCommerceState) {
  const form = state.groupBuyFormData.value
  const validDates = !form.startTime || !form.endTime || new Date(form.startTime).getTime() < new Date(form.endTime).getTime()
  return Boolean(form.activityName.trim()) && Number.isSafeInteger(form.productId) && form.productId > 0 &&
    Number.isSafeInteger(form.groupPrice) && form.groupPrice > 0 && Number.isSafeInteger(form.originalPrice) && form.originalPrice >= form.groupPrice &&
    Number.isSafeInteger(form.requiredCount) && form.requiredCount >= 2 && validDates
}

function validateShareForm(state: SocialCommerceState) {
  const form = state.shareFormData.value
  const validReward = form.rewardType === 1
    ? Number.isFinite(form.fixedAmount) && form.fixedAmount > 0
    : Number.isFinite(form.percentage) && form.percentage > 0 && form.percentage <= 1
  const validDates = !form.validFrom || !form.validTo || new Date(form.validFrom).getTime() < new Date(form.validTo).getTime()
  return Boolean(form.name.trim()) && validReward && Number.isSafeInteger(form.maxRewardCount) &&
    form.maxRewardCount >= 0 && Number.isFinite(form.maxRewardAmount) && form.maxRewardAmount >= 0 && validDates
}

function validateCommunityForm(state: SocialCommerceState) {
  const form = state.communityFormData.value
  return Boolean(form.name.trim()) && Number.isSafeInteger(form.ownerId) && form.ownerId > 0 &&
    Number.isSafeInteger(form.maxMembers) && form.maxMembers > 0
}

function validateSocialForm(state: SocialCommerceState) {
  if (state.dialogType.value === 'groupBuy') return validateGroupBuyForm(state)
  if (state.dialogType.value === 'share') return validateShareForm(state)
  return validateCommunityForm(state)
}

function createGroupBuyHandler(state: SocialCommerceState) {
  return () => createGroupBuyActivityAPI({
    ...state.groupBuyFormData.value,
    activityName: state.groupBuyFormData.value.activityName.trim(),
    startTime: state.groupBuyFormData.value.startTime || undefined,
    endTime: state.groupBuyFormData.value.endTime || undefined
  })
}

function createShareHandler(state: SocialCommerceState) {
  return () => createShareRewardConfigAPI({
    ...state.shareFormData.value,
    name: state.shareFormData.value.name.trim(),
    validFrom: state.shareFormData.value.validFrom || undefined,
    validTo: state.shareFormData.value.validTo || undefined
  })
}

function createCommunityHandler(state: SocialCommerceState) {
  return () => createCommunityAPI({
    ...state.communityFormData.value,
    name: state.communityFormData.value.name.trim(),
    description: state.communityFormData.value.description.trim() || undefined,
    avatarUrl: state.communityFormData.value.avatarUrl.trim() || undefined
  })
}

function createSocialHandlers(state: SocialCommerceState): SocialCreateHandlers {
  return {
    groupBuy: createGroupBuyHandler(state),
    share: createShareHandler(state),
    community: createCommunityHandler(state)
  }
}

function reportSocialCreateFailure(error: unknown, t: Translate) {
  console.error('Failed to create social commerce record:', error)
  ElMessage.error(t('socialCommerce.createFailed'))
}

async function completeSocialCreate(state: SocialCommerceState, refreshers: Record<ListKey, () => Promise<void>>, t: Translate) {
  state.dialogVisible.value = false
  ElMessage.success(t('socialCommerce.createSuccess'))
  await refreshers[state.activeTab.value]()
}

function finishSocialSubmit(state: SocialCommerceState, disposed: DisposedRef) {
  if (!disposed.value) state.dialogLoading.value = false
}

function createSocialSubmitHandler(state: SocialCommerceState, createHandlers: SocialCreateHandlers, refreshers: Record<ListKey, () => Promise<void>>, disposed: DisposedRef, t: Translate) {
  return async () => {
    if (state.dialogLoading.value) return
    if (!validateSocialForm(state)) return ElMessage.warning(t('socialCommerce.invalidForm'))
    state.dialogLoading.value = true
    try {
      await createHandlers[state.dialogType.value]()
      if (disposed.value) return
      await completeSocialCreate(state, refreshers, t)
    } catch (error: unknown) {
      if (!disposed.value) reportSocialCreateFailure(error, t)
    } finally {
      finishSocialSubmit(state, disposed)
    }
  }
}

function useSocialFormSubmitAction(state: SocialCommerceState, loaders: ReturnType<typeof useSocialCommerceLoaders>, disposed: DisposedRef, t: Translate) {
  const createHandlers = createSocialHandlers(state)
  const refreshers: Record<ListKey, () => Promise<void>> = {
    groupBuy: loaders.getGroupBuyList, share: loaders.getShareList,
    distribution: loaders.getDistributionList, community: loaders.getCommunityList, order: loaders.getOrderList
  }
  return createSocialSubmitHandler(state, createHandlers, refreshers, disposed, t)
}

function useSocialFormActions(state: SocialCommerceState, loaders: ReturnType<typeof useSocialCommerceLoaders>, disposed: DisposedRef, t: Translate) {
  const handleAdd = (type: DialogType) => {
    resetSocialForms(state)
    state.dialogType.value = type
    state.dialogVisible.value = true
  }
  const handleSubmit = useSocialFormSubmitAction(state, loaders, disposed, t)
  return { handleAdd, handleSubmit }
}

function useSocialCommerceLifecycle(disposed: DisposedRef, loaders: ReturnType<typeof useSocialCommerceLoaders>) {
  onMounted(() => { void loaders.getGroupBuyList() })
  onBeforeUnmount(() => {
    disposed.value = true
    Object.keys(loaders.requestIds).forEach(key => {
      loaders.requestIds[key as ListKey] += 1
    })
  })
}

function getStatusType(status: string): 'success' | 'warning' | 'info' | 'danger' | undefined {
  const map: Record<string, 'success' | 'warning' | 'info' | 'danger'> = {
    PENDING: 'info', ACTIVE: 'success', ENDED: 'warning',
    CANCELLED: 'danger', SUCCESS: 'success', FAILED: 'danger', REFUNDED: 'warning'
  }
  return map[status]
}

function getStatusLabel(status: string, t: Translate) {
  return t(`socialCommerce.status.${status.toLowerCase()}`)
}

function getRewardTypeLabel(type: number, t: Translate) {
  return type === 1 ? t('socialCommerce.fixedAmountType') : t('socialCommerce.percentageType')
}

function formatMoney(amount: number | undefined) {
  return ((amount ?? 0) / 100).toFixed(2)
}

function formatRewardAmount(amount: number | undefined) {
  return (amount ?? 0).toFixed(2)
}

function formatTime(time: string | undefined) {
  if (!time) return '-'
  const date = new Date(time)
  return Number.isNaN(date.getTime()) ? '-' : date.toLocaleString()
}

export const useSocialCommerce = () => {
  const { t } = useI18n()
  const disposed = ref(false)
  const state = useSocialCommerceState(t)
  const loaders = useSocialCommerceLoaders(state, disposed, t)
  const tabs = useSocialTabActions(state, loaders)
  const forms = useSocialFormActions(state, loaders, disposed, t)
  useSocialCommerceLifecycle(disposed, loaders)
  return {
    t, ...state, handleTabChange: tabs.handleTabChange,
    ...forms, getStatusType,
    getStatusLabel: (status: string) => getStatusLabel(status, t),
    getRewardTypeLabel: (type: number) => getRewardTypeLabel(type, t),
    formatMoney, formatRewardAmount, formatTime
  }
}
