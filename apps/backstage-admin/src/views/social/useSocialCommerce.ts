import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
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

export const useSocialCommerce = () => {
const { t } = useI18n()
type ListKey = 'groupBuy' | 'share' | 'distribution' | 'community' | 'order'
type DialogType = 'groupBuy' | 'share' | 'community'

const activeTab = ref<ListKey>('groupBuy')
const groupBuyLoading = ref(false)
const groupBuyList = ref<GroupBuyActivity[]>([])
const shareLoading = ref(false)
const shareList = ref<ShareRewardConfig[]>([])
const distributionLoading = ref(false)
const distributionList = ref<DistributionRelation[]>([])
const communityLoading = ref(false)
const communityList = ref<Community[]>([])
const orderLoading = ref(false)
const orderList = ref<GroupBuyOrder[]>([])
const dialogVisible = ref(false)
const dialogLoading = ref(false)
const dialogType = ref<DialogType>('groupBuy')
const groupBuyFormData = ref({
  activityName: '',
  productId: 0,
  groupPrice: 0,
  originalPrice: 0,
  requiredCount: 2,
  startTime: '',
  endTime: ''
})
const shareFormData = ref({
  name: '',
  rewardType: 1,
  fixedAmount: 0,
  percentage: 0,
  maxRewardCount: 0,
  maxRewardAmount: 0,
  validFrom: '',
  validTo: ''
})
const communityFormData = ref({
  name: '',
  description: '',
  ownerId: 0,
  avatarUrl: '',
  maxMembers: 100
})
const dialogTitle = computed(() => {
  const labels = {
    groupBuy: t('socialCommerce.groupBuy'),
    share: t('socialCommerce.shareRewards'),
    community: t('socialCommerce.community')
  }
  return t('socialCommerce.addTitle', { type: labels[dialogType.value] })
})

const requestIds: Record<ListKey, number> = {
  groupBuy: 0,
  share: 0,
  distribution: 0,
  community: 0,
  order: 0
}
let disposed = false

onBeforeUnmount(() => {
  disposed = true
  Object.keys(requestIds).forEach(key => {
    requestIds[key as ListKey] += 1
  })
})

const runListRequest = async <T>(
  key: ListKey,
  request: () => Promise<{ data: { data?: T[]; total?: number } }>,
  update: (items: T[]) => void,
  setLoading: (value: boolean) => void,
  label: string
) => {
  const requestId = ++requestIds[key]
  setLoading(true)
  try {
    const response = await request()
    if (disposed || requestId !== requestIds[key]) return
    update(response.data?.data ?? [])
  } catch (error: unknown) {
    if (disposed || requestId !== requestIds[key]) return
    console.error(`Failed to load social commerce ${key}:`, error)
    ElMessage.error(t('socialCommerce.loadFailed', { resource: label }))
  } finally {
    if (!disposed && requestId === requestIds[key]) setLoading(false)
  }
}

const getGroupBuyList = () => runListRequest(
  'groupBuy',
  () => getGroupBuyActivityListAPI({ pageNum: 1, pageSize: 10 }),
  items => { groupBuyList.value = items },
  value => { groupBuyLoading.value = value },
  t('socialCommerce.groupBuy')
)

const getShareList = () => runListRequest(
  'share',
  () => getShareRewardConfigListAPI({ pageNum: 1, pageSize: 10 }),
  items => { shareList.value = items },
  value => { shareLoading.value = value },
  t('socialCommerce.shareRewards')
)

const getDistributionList = () => runListRequest(
  'distribution',
  () => getDistributionRelationListAPI({ pageNum: 1, pageSize: 10 }),
  items => { distributionList.value = items },
  value => { distributionLoading.value = value },
  t('socialCommerce.distribution')
)

const getCommunityList = () => runListRequest(
  'community',
  () => getCommunityListAPI({ pageNum: 1, pageSize: 10 }),
  items => { communityList.value = items },
  value => { communityLoading.value = value },
  t('socialCommerce.community')
)

const getOrderList = () => runListRequest(
  'order',
  () => getGroupBuyOrderListAPI({ pageNum: 1, pageSize: 10 }),
  items => { orderList.value = items },
  value => { orderLoading.value = value },
  t('socialCommerce.orders')
)

const tabLoaders: Record<ListKey, () => Promise<void>> = {
  groupBuy: getGroupBuyList,
  share: getShareList,
  distribution: getDistributionList,
  community: getCommunityList,
  order: getOrderList
}

const handleTabChange = (tab: string) => {
  if (!(tab in tabLoaders)) return
  activeTab.value = tab as ListKey
  void tabLoaders[activeTab.value]()
}

const resetGroupBuyForm = () => {
  groupBuyFormData.value = {
    activityName: '',
    productId: 0,
    groupPrice: 0,
    originalPrice: 0,
    requiredCount: 2,
    startTime: '',
    endTime: ''
  }
}

const resetShareForm = () => {
  shareFormData.value = {
    name: '',
    rewardType: 1,
    fixedAmount: 0,
    percentage: 0,
    maxRewardCount: 0,
    maxRewardAmount: 0,
    validFrom: '',
    validTo: ''
  }
}

const resetCommunityForm = () => {
  communityFormData.value = {
    name: '',
    description: '',
    ownerId: 0,
    avatarUrl: '',
    maxMembers: 100
  }
}

const resetForms = () => {
  resetGroupBuyForm()
  resetShareForm()
  resetCommunityForm()
}

const handleAdd = (type: DialogType) => {
  resetForms()
  dialogType.value = type
  dialogVisible.value = true
}

const validateForm = () => {
  if (dialogType.value === 'groupBuy') {
    const form = groupBuyFormData.value
    const validDates = !form.startTime || !form.endTime || new Date(form.startTime).getTime() < new Date(form.endTime).getTime()
    return Boolean(form.activityName.trim()) && Number.isSafeInteger(form.productId) && form.productId > 0 &&
      Number.isSafeInteger(form.groupPrice) && form.groupPrice > 0 && Number.isSafeInteger(form.originalPrice) && form.originalPrice >= form.groupPrice &&
      Number.isSafeInteger(form.requiredCount) && form.requiredCount >= 2 && validDates
  }
  if (dialogType.value === 'share') {
    const form = shareFormData.value
    const validReward = form.rewardType === 1 ? Number.isFinite(form.fixedAmount) && form.fixedAmount > 0 : Number.isFinite(form.percentage) && form.percentage > 0 && form.percentage <= 1
    const validDates = !form.validFrom || !form.validTo || new Date(form.validFrom).getTime() < new Date(form.validTo).getTime()
    return Boolean(form.name.trim()) && validReward && Number.isSafeInteger(form.maxRewardCount) && form.maxRewardCount >= 0 && Number.isFinite(form.maxRewardAmount) && form.maxRewardAmount >= 0 && validDates
  }
  return Boolean(communityFormData.value.name.trim()) &&
    Number.isSafeInteger(communityFormData.value.ownerId) && communityFormData.value.ownerId > 0 &&
    Number.isSafeInteger(communityFormData.value.maxMembers) && communityFormData.value.maxMembers > 0
}

const createHandlers: Record<DialogType, () => Promise<void>> = {
  groupBuy: async () => {
    await createGroupBuyActivityAPI({
      ...groupBuyFormData.value,
      activityName: groupBuyFormData.value.activityName.trim(),
      startTime: groupBuyFormData.value.startTime || undefined,
      endTime: groupBuyFormData.value.endTime || undefined
    })
  },
  share: async () => {
    await createShareRewardConfigAPI({
      ...shareFormData.value,
      name: shareFormData.value.name.trim(),
      validFrom: shareFormData.value.validFrom || undefined,
      validTo: shareFormData.value.validTo || undefined
    })
  },
  community: async () => {
    await createCommunityAPI({
      ...communityFormData.value,
      name: communityFormData.value.name.trim(),
      description: communityFormData.value.description.trim() || undefined,
      avatarUrl: communityFormData.value.avatarUrl.trim() || undefined
    })
  }
}

const completeCreate = async () => {
  dialogVisible.value = false
  ElMessage.success(t('socialCommerce.createSuccess'))
  await tabLoaders[activeTab.value]()
}

const handleSubmit = async () => {
  if (dialogLoading.value) return
  if (!validateForm()) return ElMessage.warning(t('socialCommerce.invalidForm'))
  dialogLoading.value = true
  try {
    await createHandlers[dialogType.value]()
    if (!disposed) await completeCreate()
  } catch (error: unknown) {
    if (!disposed) reportCreateFailure(error)
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const reportCreateFailure = (error: unknown) => {
  console.error('Failed to create social commerce record:', error)
  ElMessage.error(t('socialCommerce.createFailed'))
}

const getStatusType = (status: string): 'success' | 'warning' | 'info' | 'danger' | undefined => {
  const map: Record<string, 'success' | 'warning' | 'info' | 'danger'> = {
    PENDING: 'info',
    ACTIVE: 'success',
    ENDED: 'warning',
    CANCELLED: 'danger',
    SUCCESS: 'success',
    FAILED: 'danger',
    REFUNDED: 'warning'
  }
  return map[status]
}

const getStatusLabel = (status: string) =>
  t(`socialCommerce.status.${status.toLowerCase()}`)

const getRewardTypeLabel = (type: number) =>
  type === 1 ? t('socialCommerce.fixedAmountType') : t('socialCommerce.percentageType')

const formatMoney = (amount: number | undefined) =>
  `${((amount ?? 0) / 100).toFixed(2)}`

const formatRewardAmount = (amount: number | undefined) =>
  `${(amount ?? 0).toFixed(2)}`

const formatTime = (time: string | undefined) => {
  if (!time) return '-'
  const date = new Date(time)
  return Number.isNaN(date.getTime()) ? '-' : date.toLocaleString()
}

onMounted(getGroupBuyList)

  return {
    t,
    activeTab,
    groupBuyLoading,
    groupBuyList,
    shareLoading,
    shareList,
    distributionLoading,
    distributionList,
    communityLoading,
    communityList,
    orderLoading,
    orderList,
    dialogVisible,
    dialogLoading,
    dialogType,
    groupBuyFormData,
    shareFormData,
    communityFormData,
    dialogTitle,
    handleTabChange,
    handleAdd,
    handleSubmit,
    getStatusType,
    getStatusLabel,
    getRewardTypeLabel,
    formatMoney,
    formatRewardAmount,
    formatTime
  }

}
